use super::*;
use crate::gpu::test_utils::request_native_test_gpu;
use crate::test_utils::fixture_path;
use wgpu::{SurfaceColorSpace, TextureFormat};
use xl_view::color::{
    HDR_REFERENCE_WHITE_NITS, OutputEncoding, OutputPeak, OutputTransform, SourceIntensityTarget,
    composite_linear, srgb_eotf, srgb_oetf,
};
use xl_view::decode::{DecodeLimits, decode_file};

const RENDERING_OPTIONS: RenderingOptions = RenderingOptions {
    exposure_stops: 0.0,
    background: BackgroundMode::Black,
};

fn test_surface_selection(candidate: SurfaceCandidate, peak_nits: f32) -> SurfaceSelection {
    test_surface_selection_with_output(candidate, OutputLuminance::fixed_white(peak_nits))
}

fn test_surface_selection_with_output(
    candidate: SurfaceCandidate,
    output: OutputLuminance,
) -> SurfaceSelection {
    let display_target = Ok(output);
    let capabilities = [wgpu::SurfaceFormatCapabilities {
        format: candidate.format,
        color_spaces: candidate
            .color_space
            .to_color_spaces()
            .expect("tests use an explicit color space"),
    }];
    select_required_surface(
        &capabilities,
        if candidate.color_space == SurfaceColorSpace::Bt2100Pq {
            OutputMode::Pq
        } else {
            OutputMode::Sdr
        },
        display_target,
    )
    .unwrap()
}

#[cfg(target_os = "linux")]
#[test]
fn forced_pq_bootstraps_until_wayland_identifies_the_window_output() {
    let capabilities = [
        wgpu::SurfaceFormatCapabilities {
            format: TextureFormat::Rgb10a2Unorm,
            color_spaces: wgpu::SurfaceColorSpaces::BT2100_PQ,
        },
        wgpu::SurfaceFormatCapabilities {
            format: TextureFormat::Bgra8UnormSrgb,
            color_spaces: wgpu::SurfaceColorSpaces::SRGB,
        },
    ];
    let unmatched = Err(HdrUnavailableReason::OutputUnmatched);

    let bootstrap =
        select_surface_with_wayland_bootstrap(&capabilities, OutputMode::Pq, unmatched, None)
            .unwrap();
    assert_eq!(bootstrap.candidate().color_space, SurfaceColorSpace::Srgb);
    assert_eq!(bootstrap.display_target(), unmatched);

    assert_eq!(
        select_surface_with_wayland_bootstrap(
            &capabilities,
            OutputMode::Pq,
            unmatched,
            Some("DP-1"),
        ),
        Err(SurfaceOutputError::HdrTargetUnavailable(
            HdrUnavailableReason::OutputUnmatched
        ))
    );
    assert_eq!(
        select_surface_with_wayland_bootstrap(
            &capabilities,
            OutputMode::Pq,
            Err(HdrUnavailableReason::MissingDisplayInformation),
            None,
        ),
        Err(SurfaceOutputError::HdrTargetUnavailable(
            HdrUnavailableReason::MissingDisplayInformation
        ))
    );
}

#[test]
fn device_prefers_low_memory_usage_and_allows_the_largest_window() {
    let descriptor = viewer_device_descriptor(wgpu::Limits {
        max_texture_dimension_2d: 16_384,
        ..Default::default()
    });

    assert!(
        descriptor
            .required_features
            .contains(wgpu::Features::CLEAR_TEXTURE)
    );
    assert!(matches!(
        descriptor.memory_hints,
        wgpu::MemoryHints::MemoryUsage
    ));
    assert_eq!(descriptor.required_limits.max_texture_dimension_2d, 16_384);
}

#[test]
fn hdr_metadata_describes_only_the_mapped_pq_output_peak() {
    // On Wayland the mapped peak differs from the display's own peak. The
    // metadata describes the encoded pixels, so it carries the mapped one.
    let pq_selection = test_surface_selection_with_output(
        SurfaceCandidate {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
        },
        OutputLuminance {
            peak_nits: 406.0,
            white_nits: HDR_REFERENCE_WHITE_NITS,
            display_peak_nits: 600.0,
        },
    );
    let sdr_selection = test_surface_selection(
        SurfaceCandidate {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Bgra8UnormSrgb,
        },
        750.0,
    );

    assert_eq!(
        output_hdr_metadata(pq_selection),
        Some(HdrMetadata::display_mapped_bt2020(406.0))
    );
    assert_eq!(output_hdr_metadata(sdr_selection), None);
}

#[test]
fn unavailable_native_backend_has_a_distinct_category_and_guidance() {
    let error = GpuInitializationError::BackendUnavailable(wgpu::RequestAdapterError::EnvNotSet);

    assert_eq!(error.category(), "gpu_backend_unavailable");
    assert!(
        error
            .to_string()
            .starts_with(super::super::BACKEND_UNAVAILABLE_MESSAGE)
    );

    let output_error = GpuInitializationError::from(SurfaceOutputError::SrgbSurfaceUnavailable);
    assert_eq!(output_error.category(), "gpu_output_unavailable");
}

#[test]
fn output_spaces_keep_the_working_white_and_source_peak() {
    for (color_space, format, peak_nits) in [
        (
            SurfaceColorSpace::Srgb,
            TextureFormat::Bgra8UnormSrgb,
            HDR_REFERENCE_WHITE_NITS,
        ),
        (
            SurfaceColorSpace::Bt2100Pq,
            TextureFormat::Rgb10a2Unorm,
            600.0,
        ),
    ] {
        let parameters = shader_parameters(
            test_surface_selection(
                SurfaceCandidate {
                    color_space,
                    format,
                },
                peak_nits,
            ),
            RENDERING_OPTIONS,
            None,
            HLG_PATTERN_SOURCE_PEAK_NITS,
            (1_920, 1_080),
            None,
            true,
        );
        assert_eq!(
            parameters.presentation_white_nits.to_bits(),
            HDR_REFERENCE_WHITE_NITS.to_bits()
        );
        assert_eq!(
            parameters.effective_source_peak_nits.to_bits(),
            HLG_PATTERN_SOURCE_PEAK_NITS.to_bits()
        );
    }
}

#[test]
fn output_status_says_why_hdr_is_off() {
    let format = |format, color_space: SurfaceColorSpace| wgpu::SurfaceFormatCapabilities {
        format,
        color_spaces: color_space.to_color_spaces().unwrap(),
    };
    let pq = format(TextureFormat::Rgb10a2Unorm, SurfaceColorSpace::Bt2100Pq);
    let srgb = format(TextureFormat::Bgra8UnormSrgb, SurfaceColorSpace::Srgb);
    let status = |capabilities: &[wgpu::SurfaceFormatCapabilities],
                  output_mode,
                  display_target,
                  metadata_failed| {
        let selection = select_required_surface(capabilities, output_mode, display_target).unwrap();
        output_status(selection, output_mode, metadata_failed)
    };
    let both = [pq, srgb];
    // The sidebar shows the display's own peak, which on Wayland differs from
    // the peak the output is mapped to.
    let available = Ok(OutputLuminance {
        peak_nits: 297.0,
        white_nits: HDR_REFERENCE_WHITE_NITS,
        display_peak_nits: 600.0,
    });

    let hdr = status(&both, OutputMode::Auto, available, false);
    assert_eq!(
        hdr,
        OutputStatus {
            hdr: true,
            detail: "600 nits peak".to_owned(),
            problem: None,
        }
    );
    let without_metadata = status(&both, OutputMode::Auto, available, true);
    assert!(without_metadata.problem.unwrap().contains("too dark"));

    let detail = |status: OutputStatus| {
        assert!(!status.hdr && status.problem.is_none());
        status.detail
    };
    let no_headroom = Err(super::super::display_target::HdrUnavailableReason::DisplayReportsSdr);
    assert_eq!(
        detail(status(&both, OutputMode::Auto, no_headroom, false)),
        "Display is in SDR mode"
    );
    assert_eq!(
        detail(status(&both, OutputMode::Sdr, available, false)),
        "Chosen with --output sdr"
    );
    assert_eq!(
        detail(status(&[srgb], OutputMode::Auto, available, false)),
        "GPU has no HDR output format"
    );
}

#[test]
fn shader_parameters_carry_exposure_as_a_uniform() {
    let options = RenderingOptions {
        exposure_stops: -1.25,
        ..RENDERING_OPTIONS
    };
    let parameters = shader_parameters(
        test_surface_selection(
            SurfaceCandidate {
                color_space: SurfaceColorSpace::Srgb,
                format: TextureFormat::Bgra8UnormSrgb,
            },
            HDR_REFERENCE_WHITE_NITS,
        ),
        options,
        None,
        HLG_PATTERN_SOURCE_PEAK_NITS,
        (1_920, 1_080),
        None,
        true,
    );
    assert_eq!(
        parameters.exposure_scale.to_bits(),
        (-1.25_f32).exp2().to_bits()
    );
    let effective_source_peak =
        HDR_REFERENCE_WHITE_NITS.max(HLG_PATTERN_SOURCE_PEAK_NITS * (-1.25_f32).exp2());
    assert_eq!(
        parameters.effective_source_peak_nits.to_bits(),
        effective_source_peak.to_bits(),
    );
    assert_eq!(
        parameters.effective_source_peak_pq.to_bits(),
        pq_oetf(effective_source_peak / 10_000.0).to_bits(),
    );
    assert_eq!(
        parameters.output_peak_pq.to_bits(),
        pq_oetf(HDR_REFERENCE_WHITE_NITS / 10_000.0).to_bits(),
    );
}

#[test]
fn shader_parameters_scale_the_source_peak_with_the_presentation_white() {
    let candidate = SurfaceCandidate {
        color_space: SurfaceColorSpace::Bt2100Pq,
        format: TextureFormat::Rgb10a2Unorm,
    };
    for white_nits in [120.0_f32, 300.0] {
        // The display peak differs, so the test fails if the shader takes it.
        let output = OutputLuminance {
            peak_nits: 600.0,
            white_nits,
            display_peak_nits: 900.0,
        };
        let parameters = shader_parameters(
            test_surface_selection_with_output(candidate, output),
            RENDERING_OPTIONS,
            Some((800, 600)),
            1_000.0,
            (1_920, 1_080),
            None,
            false,
        );
        // The scaled peak stays above white, so it is the effective peak.
        let source_peak_nits = 1_000.0 * (white_nits / HDR_REFERENCE_WHITE_NITS);
        assert_eq!(
            parameters.presentation_white_nits.to_bits(),
            white_nits.to_bits()
        );
        assert_eq!(
            parameters.effective_source_peak_nits.to_bits(),
            source_peak_nits.to_bits()
        );
        assert_eq!(
            parameters.effective_source_peak_pq.to_bits(),
            pq_oetf(source_peak_nits / 10_000.0).to_bits()
        );
        assert_eq!(parameters.output_peak_nits.to_bits(), 600.0_f32.to_bits());
    }

    // Three stops darker, the scaled peak falls below white. White is then
    // the effective peak, so nothing below it is tone-mapped.
    let darkened = shader_parameters(
        test_surface_selection_with_output(
            candidate,
            OutputLuminance {
                peak_nits: 600.0,
                white_nits: 300.0,
                display_peak_nits: 600.0,
            },
        ),
        RenderingOptions {
            exposure_stops: -3.0,
            ..RENDERING_OPTIONS
        },
        Some((800, 600)),
        1_000.0,
        (1_920, 1_080),
        None,
        false,
    );
    assert_eq!(
        darkened.effective_source_peak_nits.to_bits(),
        300.0_f32.to_bits()
    );
}

#[test]
fn shader_constants_mirror_the_working_white_and_hlg_pattern_peak() {
    let shader = include_str!("../shaders/presentation.wgsl");
    for expected in [
        format!("const WORKING_REFERENCE_WHITE_NITS: f32 = {HDR_REFERENCE_WHITE_NITS:?};"),
        format!("const HLG_PATTERN_SOURCE_PEAK_NITS: f32 = {HLG_PATTERN_SOURCE_PEAK_NITS:?};"),
    ] {
        assert!(
            shader.contains(&expected),
            "shader must contain `{expected}`"
        );
    }
}

#[test]
fn diagnostics_pattern_requires_the_explicit_startup_option() {
    let candidate = SurfaceCandidate {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Bgra8UnormSrgb,
    };
    let parameters = |image_dimensions, diagnostics_pattern| {
        shader_parameters(
            test_surface_selection(candidate, HDR_REFERENCE_WHITE_NITS),
            RenderingOptions {
                exposure_stops: 1.0,
                ..RENDERING_OPTIONS
            },
            image_dimensions,
            HLG_PATTERN_SOURCE_PEAK_NITS,
            (1_920, 1_080),
            None,
            diagnostics_pattern,
        )
    };

    assert_eq!(
        parameters(None, false).content_mode,
        ContentMode::EmptyState
    );
    // The welcome screen has no image to expose.
    assert_eq!(
        parameters(None, false).exposure_scale.to_bits(),
        1.0_f32.to_bits()
    );
    assert_eq!(
        parameters(None, true).content_mode,
        ContentMode::DiagnosticsPattern
    );
    assert_eq!(
        parameters(Some((800, 600)), true).content_mode,
        ContentMode::DecodedImage
    );
}

#[test]
fn unloaded_source_peak_matches_the_visible_content() {
    assert_eq!(
        unloaded_source_peak_nits(false).to_bits(),
        HDR_REFERENCE_WHITE_NITS.to_bits()
    );
    assert_eq!(
        unloaded_source_peak_nits(true).to_bits(),
        HLG_PATTERN_SOURCE_PEAK_NITS.to_bits()
    );
}

#[test]
fn background_modes_have_stable_shader_values_and_cycle() {
    let shader = include_str!("../shaders/presentation.wgsl");
    let modes = [
        (BackgroundMode::Black, "BACKGROUND_BLACK"),
        (BackgroundMode::MiddleGray, "BACKGROUND_MIDDLE_GRAY"),
        (BackgroundMode::White, "BACKGROUND_WHITE"),
        (BackgroundMode::Checkerboard, "BACKGROUND_CHECKERBOARD"),
    ];
    for (index, &(mode, shader_name)) in modes.iter().enumerate() {
        let expected = format!(
            "const {shader_name}: u32 = {}u;",
            background_shader_mode(mode)
        );
        assert!(
            shader.contains(&expected),
            "shader must contain `{expected}`"
        );
        assert_eq!(next_background(mode), modes[(index + 1) % modes.len()].0);
    }
}

#[test]
fn resampling_reserves_gpu_memory_before_tiles() {
    let viewport = (3840, 2160);
    let view = ViewTransform::fit(
        PhysicalSize::new(8000, 4000),
        PhysicalSize::new(viewport.0, viewport.1),
    );
    let target = resampling_target(viewport, view.scale(), 16_384).expect("non-1:1 view");
    let required = target.gpu_budget_bytes();
    let coarse_bytes = 32 * 1024 * 1024;
    let total_bytes = coarse_bytes + required;
    let reservation = resampling_reservation(viewport, view, 16_384, total_bytes - coarse_bytes);
    let reserved = reservation.bytes();

    assert_eq!(reservation, ResamplingReservation::Reserved(target));
    assert_eq!(reserved, required);
    assert_eq!(
        maximum_capacity(100, total_bytes - coarse_bytes - reserved, u32::MAX),
        0
    );
    assert_eq!(
        resampling_reservation(viewport, view, 16_384, required - 1),
        ResamplingReservation::Insufficient {
            required,
            available: required - 1,
        }
    );

    let one_tile = rgba16f_texture_budget_bytes(
        tile_texture_extent(),
        tile_texture_extent(),
        crate::gpu::tiles::TILE_MIP_LEVEL_COUNT,
        1,
    );
    assert_eq!(maximum_capacity(100, one_tile - 1, u32::MAX), 0);
    assert_eq!(maximum_capacity(100, one_tile, u32::MAX), 1);

    let unit_view = ViewTransform::fit(
        PhysicalSize::new(viewport.0, viewport.1),
        PhysicalSize::new(viewport.0, viewport.1),
    );
    assert_eq!(
        resampling_reservation(viewport, unit_view, 16_384, u64::MAX),
        ResamplingReservation::NotRequired
    );
}

#[test]
#[ignore = "requires a native GPU adapter for offscreen tile-boundary execution"]
fn tiled_shader_matches_continuous_sampling_across_boundaries() {
    const IMAGE_WIDTH: u32 = TILE_SIZE * 2;
    const IMAGE_HEIGHT: u32 = 2;
    const VIEWPORT_WIDTH: u32 = 8;
    const VIEWPORT_HEIGHT: u32 = 2;

    let (device, queue) = request_native_test_gpu(
        wgpu::Features::empty(),
        "tile-boundary test requires a native GPU adapter",
    );

    let mut fixture = Vec::with_capacity(usize::try_from(IMAGE_WIDTH * IMAGE_HEIGHT * 4).unwrap());
    for _ in 0..IMAGE_HEIGHT {
        for x in 0..IMAGE_WIDTH {
            let value = f32::from(u16::try_from(x).unwrap())
                / f32::from(u16::try_from(IMAGE_WIDTH - 1).unwrap());
            fixture.extend_from_slice(&[value, 0.25, 1.0 - value, 1.0]);
        }
    }
    let cache =
        TileCache::from_canonical_pixels(&device, &queue, &fixture, IMAGE_WIDTH, IMAGE_HEIGHT);

    for scale in [0.5, 0.75, 1.0, 1.5, 2.0] {
        let mut view = ViewTransform::fit(
            PhysicalSize::new(IMAGE_WIDTH, IMAGE_HEIGHT),
            PhysicalSize::new(VIEWPORT_WIDTH, VIEWPORT_HEIGHT),
        );
        view.set_one_to_one(scale);
        let desired_center = 511.5 + 1.5 / scale;
        view.pan_by((512.0 - desired_center) * scale, 0.0);
        let reference = render_offscreen_scene(
            &device,
            &queue,
            SurfaceColorSpace::Srgb,
            TextureFormat::Rgba8UnormSrgb,
            OutputLuminance::fixed_white(HDR_REFERENCE_WHITE_NITS),
            BackgroundMode::Black,
            0.0,
            HDR_REFERENCE_WHITE_NITS,
            Some(&fixture),
            None,
            None,
            &[],
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            (VIEWPORT_WIDTH, VIEWPORT_HEIGHT),
            Some(view),
        );
        let tiled = render_offscreen_scene(
            &device,
            &queue,
            SurfaceColorSpace::Srgb,
            TextureFormat::Rgba8UnormSrgb,
            OutputLuminance::fixed_white(HDR_REFERENCE_WHITE_NITS),
            BackgroundMode::Black,
            0.0,
            HDR_REFERENCE_WHITE_NITS,
            None,
            None,
            Some(&cache),
            &[],
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            (VIEWPORT_WIDTH, VIEWPORT_HEIGHT),
            Some(view),
        );
        for (pixel, (reference, tiled)) in reference.iter().zip(&tiled).enumerate() {
            for (channel, (&reference, &tiled)) in reference.iter().zip(tiled).enumerate() {
                assert!(
                    (reference - tiled).abs() <= 5.0e-3,
                    "scale {scale}, pixel {pixel}, channel {channel}: reference {reference}, tiled {tiled}",
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a native GPU adapter for offscreen image-edge execution"]
fn a_fragment_on_the_far_image_edge_shows_the_background() {
    // Five tiles: above 2,048 pixels an f32 epsilon below the extent rounds
    // back to the extent, so only a half-open test keeps the tile index valid.
    const IMAGE_WIDTH: u32 = TILE_SIZE * 5;
    const IMAGE_HEIGHT: u32 = 2;
    const SCALE: f64 = 0.25;
    // At this scale the centered image spans viewport pixels 0 to 639, and
    // pixel 640 is centered exactly on the image's right edge.
    const VIEWPORT_WIDTH: u32 = 641;
    const EDGE_PIXEL: usize = 640;

    let (device, queue) = request_native_test_gpu(
        wgpu::Features::empty(),
        "image-edge test requires a native GPU adapter",
    );
    let fixture =
        [0.5, 0.25, 0.75, 1.0].repeat(usize::try_from(IMAGE_WIDTH * IMAGE_HEIGHT).unwrap());
    let cache =
        TileCache::from_canonical_pixels(&device, &queue, &fixture, IMAGE_WIDTH, IMAGE_HEIGHT);
    let mut view = ViewTransform::fit(
        PhysicalSize::new(IMAGE_WIDTH, IMAGE_HEIGHT),
        PhysicalSize::new(VIEWPORT_WIDTH, 1),
    );
    view.set_one_to_one(SCALE);

    for (path, canonical_pixels, tiled_resources) in [
        ("coarse", Some(fixture.as_slice()), None),
        ("tiled", None, Some(&cache)),
    ] {
        let actual = render_offscreen_scene(
            &device,
            &queue,
            SurfaceColorSpace::Srgb,
            TextureFormat::Rgba8UnormSrgb,
            OutputLuminance::fixed_white(HDR_REFERENCE_WHITE_NITS),
            BackgroundMode::Black,
            0.0,
            HDR_REFERENCE_WHITE_NITS,
            canonical_pixels,
            None,
            tiled_resources,
            &[],
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            (VIEWPORT_WIDTH, 1),
            Some(view),
        );
        for pixel in [0, EDGE_PIXEL - 1] {
            assert!(
                actual[pixel][..3].iter().all(|&channel| channel > 0.1),
                "{path} pixel {pixel} should show the image: {:?}",
                actual[pixel],
            );
        }
        assert!(
            actual[EDGE_PIXEL][..3]
                .iter()
                .all(|&channel| channel == 0.0),
            "{path} pixel {EDGE_PIXEL} should show the background: {:?}",
            actual[EDGE_PIXEL],
        );
    }
}

#[test]
#[ignore = "requires a native GPU adapter for offscreen 1:1 sampling execution"]
fn one_to_one_copies_image_pixels_exactly() {
    const IMAGE_WIDTH: u32 = 8;
    const IMAGE_HEIGHT: u32 = 2;
    // An odd viewport puts the unsnapped centers between image pixels.
    const VIEWPORT_WIDTH: u32 = 7;
    const TOLERANCE: f32 = 2.0 / 255.0;

    let (device, queue) = request_native_test_gpu(
        wgpu::Features::empty(),
        "1:1 sampling test requires a native GPU adapter",
    );
    // One-pixel black and white columns: averaging neighbors gives gray.
    let fixture = (0..IMAGE_WIDTH * IMAGE_HEIGHT)
        .flat_map(|index| {
            let level = f32::from(u8::try_from(index % IMAGE_WIDTH % 2).unwrap());
            [level, level, level, 1.0]
        })
        .collect::<Vec<_>>();
    let cache =
        TileCache::from_canonical_pixels(&device, &queue, &fixture, IMAGE_WIDTH, IMAGE_HEIGHT);
    let mut view = ViewTransform::fit(
        PhysicalSize::new(IMAGE_WIDTH, IMAGE_HEIGHT),
        PhysicalSize::new(VIEWPORT_WIDTH, 1),
    );
    view.set_one_to_one(1.0);

    for (path, canonical_pixels, tiled_resources) in [
        ("coarse", Some(fixture.as_slice()), None),
        ("tiled", None, Some(&cache)),
    ] {
        let actual = render_offscreen_scene(
            &device,
            &queue,
            SurfaceColorSpace::Srgb,
            TextureFormat::Rgba8UnormSrgb,
            OutputLuminance::fixed_white(HDR_REFERENCE_WHITE_NITS),
            BackgroundMode::Black,
            0.0,
            HDR_REFERENCE_WHITE_NITS,
            canonical_pixels,
            None,
            tiled_resources,
            &[],
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            (VIEWPORT_WIDTH, 1),
            Some(view),
        );
        for (x, pixel) in actual.iter().enumerate() {
            let expected = if pixel[0] > 0.5 { 1.0 } else { 0.0 };
            assert!(
                pixel[..3]
                    .iter()
                    .all(|&channel| (channel - expected).abs() <= TOLERANCE),
                "{path} pixel {x} should be black or white: {pixel:?}",
            );
        }
        assert!(
            actual
                .windows(2)
                .all(|pair| (pair[0][0] - pair[1][0]).abs() > 0.5),
            "{path} columns should alternate: {actual:?}",
        );
    }
}

const OFFSCREEN_WIDTH: u32 = 7;
const OFFSCREEN_HEIGHT: u32 = 2;
const PATCH_NITS: [f32; 7] = [
    0.0,
    100.0,
    HDR_REFERENCE_WHITE_NITS,
    1_000.0,
    4_000.0,
    10_000.0,
    12_000.0,
];

struct OffscreenTestGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

#[derive(Clone, Copy)]
struct OffscreenRenderRequest<'a> {
    color_space: SurfaceColorSpace,
    format: TextureFormat,
    peak_nits: f32,
    background: BackgroundMode,
    source_peak_nits: f32,
    canonical_pixels: Option<&'a [f32]>,
    /// Drawn by egui over the whole viewport.
    ui_pixel: Option<egui::Color32>,
    tiled_resources: Option<&'a TileCache>,
    blur_panels: &'a [BlurPanel],
}

#[derive(Clone, Copy)]
struct OffscreenOutputCase {
    color_space: SurfaceColorSpace,
    format: TextureFormat,
    encoding: OutputEncoding,
    peak_nits: f32,
    /// Allowed error in the target's code values, where the GPU rounds.
    tolerance: f64,
}

impl OffscreenOutputCase {
    /// The GPU may store either code next to the exact value, and near white
    /// one sRGB code spans more than 2/255 of linear light. So pixels are
    /// compared in code values, not in the decoded readback. Rounding undoes
    /// the f32 readback error, so a GPU code is exact again.
    fn assert_pixel(self, context: &str, actual: &[f32; 4], expected: [f64; 4]) {
        assert_rgba_close(
            &format!("{context}, in codes"),
            self.codes(actual.map(f64::from)).map(f64::round),
            self.codes(expected),
            self.tolerance,
        );
    }

    /// Maps a pixel to code values, clamped like a UNORM store. The 2-bit
    /// alpha of a 10-bit target is scaled like its color channels.
    fn codes(self, rgba: [f64; 4]) -> [f64; 4] {
        let unorm = |value: f64| value.clamp(0.0, 1.0);
        match self.format {
            TextureFormat::Rgba8UnormSrgb => {
                let [red, green, blue, alpha] = rgba.map(unorm);
                [
                    srgb_oetf(red) * 255.0,
                    srgb_oetf(green) * 255.0,
                    srgb_oetf(blue) * 255.0,
                    alpha * 255.0,
                ]
            }
            TextureFormat::Rgb10a2Unorm => rgba.map(|value| unorm(value) * 1_023.0),
            _ => unreachable!("offscreen test used unsupported target format"),
        }
    }
}

impl OffscreenTestGpu {
    fn new() -> Self {
        // Production image state clears tile textures, as the real device allows.
        let (device, queue) = request_native_test_gpu(
            wgpu::Features::CLEAR_TEXTURE,
            "offscreen color test requires a native GPU adapter",
        );
        Self { device, queue }
    }

    fn render(&self, request: OffscreenRenderRequest<'_>) -> Vec<[f32; 4]> {
        self.render_with_exposure(request, 0.0)
    }

    fn render_with_exposure(
        &self,
        request: OffscreenRenderRequest<'_>,
        exposure_stops: f32,
    ) -> Vec<[f32; 4]> {
        self.render_with_output(request, exposure_stops, HDR_REFERENCE_WHITE_NITS)
    }

    fn render_with_output(
        &self,
        request: OffscreenRenderRequest<'_>,
        exposure_stops: f32,
        white_nits: f32,
    ) -> Vec<[f32; 4]> {
        let has_image = request.canonical_pixels.is_some() || request.tiled_resources.is_some();
        render_offscreen_scene(
            &self.device,
            &self.queue,
            request.color_space,
            request.format,
            OutputLuminance {
                peak_nits: request.peak_nits,
                white_nits,
                display_peak_nits: request.peak_nits,
            },
            request.background,
            exposure_stops,
            request.source_peak_nits,
            request.canonical_pixels,
            request.ui_pixel,
            request.tiled_resources,
            request.blur_panels,
            (OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT),
            (OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT),
            has_image.then(|| {
                ViewTransform::fit(
                    PhysicalSize::new(OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT),
                    PhysicalSize::new(OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT),
                )
            }),
        )
    }
}

#[test]
#[ignore = "requires a native GPU adapter for offscreen shader execution"]
fn offscreen_shader_pixels_match_cpu_reference() {
    let gpu = OffscreenTestGpu::new();
    let luminance_fixture = canonical_luminance_fixture();

    assert_tiled_sampling_matches_canonical(&gpu);
    assert_output_transforms_match_reference(&gpu, &luminance_fixture);
    assert_exposure_matches_reference(&gpu, &luminance_fixture);
    assert_hdr_color_mapping_matches_reference(&gpu);
    assert_alpha_compositing_matches_reference(&gpu);
    assert_exposure_leaves_the_background_unexposed(&gpu);
    assert_transparent_pixels_use_background(&gpu);
    assert_ui_composition_matches_reference(&gpu, &luminance_fixture);
    assert_translucent_ui_blends_in_linear_light(&gpu);
    assert_sdr_white_matches_reference(&gpu);
    assert_presentation_white_matches_reference(&gpu, &luminance_fixture);
    assert_sdr_chromatic_fallback_matches_reference(&gpu);
    assert_negative_pixels_match_reference(&gpu);
    assert_measured_linear_peak_reaches_presentation(&gpu);
    assert_frosted_panels_compress_the_backdrop(&gpu);
}

fn canonical_luminance_fixture() -> Vec<f32> {
    let mut fixture =
        Vec::with_capacity(usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap());
    for _ in 0..OFFSCREEN_HEIGHT {
        for nits in PATCH_NITS {
            let working = nits / HDR_REFERENCE_WHITE_NITS;
            fixture.extend_from_slice(&[working, working, working, 1.0]);
        }
    }
    fixture
}

fn tiled_color_fixture() -> Vec<f32> {
    (0..usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT).unwrap())
        .flat_map(|index| {
            let alpha = [0.25, 0.5, 0.75, 1.0][index % 4];
            [
                f32::from(
                    u16::try_from(index % usize::try_from(OFFSCREEN_WIDTH).unwrap()).unwrap(),
                ) / 8.0,
                f32::from(
                    u16::try_from(index / usize::try_from(OFFSCREEN_WIDTH).unwrap()).unwrap(),
                ) / 2.0,
                0.125,
                alpha,
            ]
        })
        .collect()
}

fn assert_tiled_sampling_matches_canonical(gpu: &OffscreenTestGpu) {
    let fixture = tiled_color_fixture();
    let tiled_cache = TileCache::from_canonical_pixels(
        &gpu.device,
        &gpu.queue,
        &fixture,
        OFFSCREEN_WIDTH,
        OFFSCREEN_HEIGHT,
    );
    let reference = gpu.render(OffscreenRenderRequest {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        background: BackgroundMode::Checkerboard,
        source_peak_nits: HDR_REFERENCE_WHITE_NITS,
        canonical_pixels: Some(&fixture),
        ui_pixel: None,
        tiled_resources: None,
        blur_panels: &[],
    });
    let tiled = gpu.render(OffscreenRenderRequest {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        background: BackgroundMode::Checkerboard,
        source_peak_nits: HDR_REFERENCE_WHITE_NITS,
        canonical_pixels: None,
        ui_pixel: None,
        tiled_resources: Some(&tiled_cache),
        blur_panels: &[],
    });

    for (index, (reference, tiled)) in reference.iter().zip(&tiled).enumerate() {
        assert_rgba_close(
            &format!("tiled shader pixel {index}"),
            tiled.map(f64::from),
            reference.map(f64::from),
            1.0e-3,
        );
    }
}

fn assert_output_transforms_match_reference(gpu: &OffscreenTestGpu, fixture: &[f32]) {
    let cases = [
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits: 600.0,
            tolerance: 2.0,
        },
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
            encoding: OutputEncoding::SdrSrgbHardware,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 2.0,
        },
    ];

    for case in cases {
        let actual = gpu.render(OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background: BackgroundMode::Black,
            source_peak_nits: HLG_PATTERN_SOURCE_PEAK_NITS,
            canonical_pixels: Some(fixture),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: &[],
        });
        let reference = output_reference(case, 1_000.0);
        for (index, nits) in PATCH_NITS.map(f64::from).into_iter().enumerate() {
            let working = nits / f64::from(HDR_REFERENCE_WHITE_NITS);
            case.assert_pixel(
                &format!("{:?} patch {nits}", case.color_space),
                &actual[index],
                reference.transform([working, working, working, 1.0]),
            );
        }
    }
}

fn assert_exposure_matches_reference(gpu: &OffscreenTestGpu, fixture: &[f32]) {
    let cases = [
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 2.0,
        },
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
            encoding: OutputEncoding::SdrSrgbHardware,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 2.0,
        },
    ];
    for case in cases {
        for (source_peak_nits, exposure_stops) in [(1_000.0, -1.0), (HDR_REFERENCE_WHITE_NITS, 1.0)]
        {
            let actual = gpu.render_with_exposure(
                OffscreenRenderRequest {
                    color_space: case.color_space,
                    format: case.format,
                    peak_nits: case.peak_nits,
                    background: BackgroundMode::Black,
                    source_peak_nits,
                    canonical_pixels: Some(fixture),
                    ui_pixel: None,
                    tiled_resources: None,
                    blur_panels: &[],
                },
                exposure_stops,
            );
            let reference = OutputTransform {
                exposure_stops: f64::from(exposure_stops),
                ..output_reference(case, source_peak_nits)
            };
            for (index, nits) in PATCH_NITS.map(f64::from).into_iter().enumerate() {
                let working = nits / f64::from(HDR_REFERENCE_WHITE_NITS);
                case.assert_pixel(
                    &format!(
                        "{:?} source peak {source_peak_nits} exposure {exposure_stops:+.1}, patch {nits}",
                        case.color_space
                    ),
                    &actual[index],
                    reference.transform([working, working, working, 1.0]));
            }
        }
    }
}

fn assert_hdr_color_mapping_matches_reference(gpu: &OffscreenTestGpu) {
    let colors_nits = [
        [1_000.0, 250.0, 40.0],
        [50.0, 600.0, 120.0],
        [40.0, 200.0, 1_000.0],
        [400.0, 400.0, 400.0],
        [203.0, 203.0, 203.0],
        [20.0, 5.0, 1.0],
        [0.0, 0.0, 0.0],
    ];
    let fixture = (0..OFFSCREEN_HEIGHT)
        .flat_map(|_| {
            colors_nits.into_iter().flat_map(|rgb| {
                [
                    rgb[0] / HDR_REFERENCE_WHITE_NITS,
                    rgb[1] / HDR_REFERENCE_WHITE_NITS,
                    rgb[2] / HDR_REFERENCE_WHITE_NITS,
                    1.0,
                ]
            })
        })
        .collect::<Vec<_>>();
    for case in [
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits: 600.0,
            tolerance: 2.0,
        },
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
            encoding: OutputEncoding::SdrSrgbHardware,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 2.0,
        },
    ] {
        // At the display peak the curve is off, and brighter colors still clip.
        for source_peak_nits in [HLG_PATTERN_SOURCE_PEAK_NITS, case.peak_nits] {
            let actual = gpu.render(OffscreenRenderRequest {
                color_space: case.color_space,
                format: case.format,
                peak_nits: case.peak_nits,
                background: BackgroundMode::Black,
                source_peak_nits,
                canonical_pixels: Some(&fixture),
                ui_pixel: None,
                tiled_resources: None,
                blur_panels: &[],
            });
            let reference = output_reference(case, source_peak_nits);
            for (index, rgb) in colors_nits.into_iter().enumerate() {
                let working = rgb.map(|channel| f64::from(channel / HDR_REFERENCE_WHITE_NITS));
                case.assert_pixel(
                    &format!(
                        "{:?} source peak {source_peak_nits}, HDR color {index}",
                        case.color_space
                    ),
                    &actual[index],
                    reference.transform([working[0], working[1], working[2], 1.0]),
                );
            }
        }
    }
}

fn assert_alpha_compositing_matches_reference(gpu: &OffscreenTestGpu) {
    let mut fixture =
        vec![0.0_f32; usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap()];
    for row in 0..usize::try_from(OFFSCREEN_HEIGHT).unwrap() {
        for (x, alpha) in [0.0, 0.5, 1.0].into_iter().enumerate() {
            let offset = (row * usize::try_from(OFFSCREEN_WIDTH).unwrap() + x) * 4;
            fixture[offset..offset + 4].copy_from_slice(&[alpha, 0.0, 0.0, alpha]);
        }
    }
    let actual = gpu.render(OffscreenRenderRequest {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        background: BackgroundMode::Checkerboard,
        source_peak_nits: HLG_PATTERN_SOURCE_PEAK_NITS,
        canonical_pixels: Some(&fixture),
        ui_pixel: None,
        tiled_resources: None,
        blur_panels: &[],
    });
    let case = OffscreenOutputCase {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        encoding: OutputEncoding::SdrSrgbHardware,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        tolerance: 2.0,
    };
    let reference = output_reference(case, 1_000.0);
    for (x, alpha) in [0.0, 0.5, 1.0].into_iter().enumerate() {
        let composite = composite_linear([1.0, 0.0, 0.0, alpha], [0.18; 3]);
        case.assert_pixel(
            &format!("alpha {alpha}"),
            &actual[x],
            reference.transform([composite[0], composite[1], composite[2], 1.0]),
        );
    }
}

fn assert_exposure_leaves_the_background_unexposed(gpu: &OffscreenTestGpu) {
    const EXPOSURE_STOPS: f32 = -1.0;
    const SOURCE_PEAK_NITS: f32 = 1_000.0;
    const BACKGROUND: f64 = 0.18;
    let mut fixture =
        vec![0.0_f32; usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap()];
    for row in 0..usize::try_from(OFFSCREEN_HEIGHT).unwrap() {
        for (x, alpha) in [0.0, 0.5, 1.0].into_iter().enumerate() {
            let offset = (row * usize::try_from(OFFSCREEN_WIDTH).unwrap() + x) * 4;
            fixture[offset..offset + 4].copy_from_slice(&[alpha, 0.0, 0.0, alpha]);
        }
    }
    let case = OffscreenOutputCase {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        encoding: OutputEncoding::SdrSrgbHardware,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        tolerance: 2.0,
    };
    let actual = gpu.render_with_exposure(
        OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background: BackgroundMode::MiddleGray,
            source_peak_nits: SOURCE_PEAK_NITS,
            canonical_pixels: Some(&fixture),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: &[],
        },
        EXPOSURE_STOPS,
    );
    let reference = OutputTransform {
        exposure_stops: f64::from(EXPOSURE_STOPS),
        ..output_reference(case, SOURCE_PEAK_NITS)
    };
    // The reference exposes all of its input. Dividing the background by the
    // exposure scale cancels that, so only the image is exposed.
    let background = BACKGROUND / f64::from(EXPOSURE_STOPS).exp2();
    for (x, alpha) in [0.0, 0.5, 1.0].into_iter().enumerate() {
        let composite = composite_linear([1.0, 0.0, 0.0, alpha], [background; 3]);
        case.assert_pixel(
            &format!("alpha {alpha} at {EXPOSURE_STOPS:+} stops over middle gray"),
            &actual[x],
            reference.transform([composite[0], composite[1], composite[2], 1.0]),
        );
    }
}

fn assert_transparent_pixels_use_background(gpu: &OffscreenTestGpu) {
    let fixture = vec![0.0_f32; usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap()];
    let case = OffscreenOutputCase {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        encoding: OutputEncoding::SdrSrgbHardware,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        tolerance: 2.0,
    };
    let reference = output_reference(case, 1_000.0);
    for (background, level) in [
        (BackgroundMode::Black, 0.0),
        (BackgroundMode::Checkerboard, 0.18),
        (BackgroundMode::White, 1.0),
        (BackgroundMode::MiddleGray, 0.18),
    ] {
        let actual = gpu.render(OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background,
            source_peak_nits: HLG_PATTERN_SOURCE_PEAK_NITS,
            canonical_pixels: Some(&fixture),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: &[],
        });
        case.assert_pixel(
            &format!("{background:?} background"),
            &actual[0],
            reference.transform([level, level, level, 1.0]),
        );
    }
}

fn assert_ui_composition_matches_reference(gpu: &OffscreenTestGpu, fixture: &[f32]) {
    let cases = [
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits: 600.0,
            tolerance: 2.0,
        },
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
            encoding: OutputEncoding::SdrSrgbHardware,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 1.0,
        },
    ];

    for case in cases {
        let actual = gpu.render(OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background: BackgroundMode::Black,
            source_peak_nits: HLG_PATTERN_SOURCE_PEAK_NITS,
            canonical_pixels: Some(fixture),
            ui_pixel: Some(egui::Color32::WHITE),
            tiled_resources: None,
            blur_panels: &[],
        });
        let expected = output_reference(case, HDR_REFERENCE_WHITE_NITS).transform([1.0; 4]);
        case.assert_pixel(
            &format!("{:?} UI pixel", case.color_space),
            &actual[0],
            expected,
        );
    }
}

/// egui premultiplies its sRGB-encoded colors by alpha. Half transparent
/// white must still add half of UI white in linear light, not the much
/// darker value that decoding the premultiplied color gives.
fn assert_translucent_ui_blends_in_linear_light(gpu: &OffscreenTestGpu) {
    let black = vec![0.0_f32; usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap()];
    let cases = [
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits: 600.0,
            tolerance: 2.0,
        },
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
            encoding: OutputEncoding::SdrSrgbHardware,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 1.0,
        },
    ];
    for case in cases {
        let actual = gpu.render(OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background: BackgroundMode::Black,
            source_peak_nits: HDR_REFERENCE_WHITE_NITS,
            canonical_pixels: Some(&black),
            ui_pixel: Some(egui::Color32::from_white_alpha(128)),
            tiled_resources: None,
            blur_panels: &[],
        });
        let half = 128.0 / 255.0;
        let expected =
            output_reference(case, HDR_REFERENCE_WHITE_NITS).transform([half, half, half, 1.0]);
        case.assert_pixel(
            &format!("{:?} half transparent UI", case.color_space),
            &actual[0],
            expected,
        );
    }
}

fn assert_sdr_white_matches_reference(gpu: &OffscreenTestGpu) {
    let fixture = vec![1.0_f32; usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap()];
    let cases = [
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits: 600.0,
            tolerance: 2.0,
        },
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
            encoding: OutputEncoding::SdrSrgbHardware,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 1.0,
        },
    ];

    for case in cases {
        let actual = gpu.render(OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background: BackgroundMode::Black,
            source_peak_nits: HDR_REFERENCE_WHITE_NITS,
            canonical_pixels: Some(&fixture),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: &[],
        });
        let reference = output_reference(case, HDR_REFERENCE_WHITE_NITS);
        case.assert_pixel(
            &format!("{:?} SDR white", case.color_space),
            &actual[0],
            reference.transform([1.0; 4]),
        );
    }
}

/// With a platform SDR white, such as from the Windows brightness slider,
/// working-space white, HDR highlights and UI white all follow that white.
fn assert_presentation_white_matches_reference(gpu: &OffscreenTestGpu, fixture: &[f32]) {
    // White, display peak, source peak and exposure. At +1 EV the patches
    // land in the middle of the tone curve. The last two cases are SDR images:
    // on a dim Windows display with 80-nit white and a 200-nit peak, which used
    // to fall back to sRGB, and on macOS without EDR headroom.
    for (white_nits, peak_nits, source_peak_nits, exposure_stops) in [
        (120.0, 600.0, 1_000.0, 0.0),
        (300.0, 600.0, 1_000.0, 0.0),
        (300.0, 600.0, 1_000.0, 1.0),
        (80.0, 200.0, HDR_REFERENCE_WHITE_NITS, 0.0),
        (100.0, 100.0, HDR_REFERENCE_WHITE_NITS, 0.0),
    ] {
        let case = OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits,
            tolerance: 2.0,
        };
        let request = OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits,
            background: BackgroundMode::Black,
            source_peak_nits,
            canonical_pixels: Some(fixture),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: &[],
        };
        let context =
            format!("{white_nits}-nit white, {peak_nits}-nit peak, {exposure_stops:+} EV");
        let image = gpu.render_with_output(request, exposure_stops, white_nits);
        let reference = OutputTransform {
            presentation_white_nits: f64::from(white_nits),
            exposure_stops: f64::from(exposure_stops),
            ..output_reference(case, source_peak_nits)
        };
        for (index, nits) in PATCH_NITS.map(f64::from).into_iter().enumerate() {
            let working = nits / f64::from(HDR_REFERENCE_WHITE_NITS);
            case.assert_pixel(
                &format!("{context}, patch {nits}"),
                &image[index],
                reference.transform([working, working, working, 1.0]),
            );
        }

        // Exposure leaves the UI alone, so its white is the unexposed white.
        let ui = gpu.render_with_output(
            OffscreenRenderRequest {
                ui_pixel: Some(egui::Color32::WHITE),
                ..request
            },
            exposure_stops,
            white_nits,
        );
        let ui_white = OutputTransform {
            presentation_white_nits: f64::from(white_nits),
            ..output_reference(case, HDR_REFERENCE_WHITE_NITS)
        };
        case.assert_pixel(
            &format!("{context}, UI pixel"),
            &ui[0],
            ui_white.transform([1.0; 4]),
        );
    }
}

fn assert_sdr_chromatic_fallback_matches_reference(gpu: &OffscreenTestGpu) {
    let working = [
        500.0 / HDR_REFERENCE_WHITE_NITS,
        0.0,
        800.0 / HDR_REFERENCE_WHITE_NITS,
        1.0,
    ];
    let fixture = working
        .into_iter()
        .cycle()
        .take(usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap())
        .collect::<Vec<_>>();
    let case = OffscreenOutputCase {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        encoding: OutputEncoding::SdrSrgbHardware,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        tolerance: 1.0,
    };
    let actual = gpu.render(OffscreenRenderRequest {
        color_space: case.color_space,
        format: case.format,
        peak_nits: case.peak_nits,
        background: BackgroundMode::Black,
        source_peak_nits: HDR_REFERENCE_WHITE_NITS,
        canonical_pixels: Some(&fixture),
        ui_pixel: None,
        tiled_resources: None,
        blur_panels: &[],
    });
    let reference = output_reference(case, HDR_REFERENCE_WHITE_NITS);
    case.assert_pixel(
        "SDR chromatic fallback",
        &actual[0],
        reference.transform(working.map(f64::from)),
    );
}

fn assert_negative_pixels_match_reference(gpu: &OffscreenTestGpu) {
    let patches = [
        [-0.25, 0.5, 0.5, 0.5],
        [-0.25, 0.5, 0.5, 1.0],
        [0.5, -0.25, 0.5, 1.0],
        [0.5, 0.5, -0.25, 1.0],
        [0.25, 0.5, 0.5, 1.0],
        [-0.25, 0.5, 0.5, 0.0],
        [1.0, 1.0, 1.0, 1.0],
    ];
    let premultiplied =
        patches.map(|[red, green, blue, alpha]| [red * alpha, green * alpha, blue * alpha, alpha]);
    let fixture: Vec<f32> = premultiplied
        .into_iter()
        .flatten()
        .cycle()
        .take(56)
        .collect();
    for (color_space, format, encoding) in [
        (
            SurfaceColorSpace::Srgb,
            TextureFormat::Rgba8UnormSrgb,
            OutputEncoding::SdrSrgbHardware,
        ),
        (
            SurfaceColorSpace::Bt2100Pq,
            TextureFormat::Rgb10a2Unorm,
            OutputEncoding::Pq,
        ),
    ] {
        let case = OffscreenOutputCase {
            color_space,
            format,
            encoding,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 2.0,
        };
        let actual = gpu.render(OffscreenRenderRequest {
            color_space,
            format,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            background: BackgroundMode::White,
            source_peak_nits: HDR_REFERENCE_WHITE_NITS,
            canonical_pixels: Some(&fixture),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: &[],
        });
        let reference = output_reference(case, HDR_REFERENCE_WHITE_NITS);
        for (index, patch) in patches.into_iter().enumerate() {
            let composite = composite_linear(patch.map(f64::from), [1.0; 3]);
            case.assert_pixel(
                "negative image RGB",
                &actual[index],
                reference.transform([composite[0], composite[1], composite[2], 1.0]),
            );
        }
    }
}

fn assert_measured_linear_peak_reaches_presentation(gpu: &OffscreenTestGpu) {
    const MEASURED_PEAK_NITS: f32 = 812.0;
    let image = decode_file(
        &fixture_path("jxl/linear-highlights.jxl"),
        DecodeLimits::from_memory_ceiling_mib(4),
    )
    .unwrap();
    let viewport = (OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT);
    assert_eq!((image.width, image.height), viewport);
    let workers = WorkerContext {
        device: gpu.device.clone(),
        queue: gpu.queue.clone(),
        work_ready: Arc::new(|| {}),
        submission_lock: Arc::new(Mutex::new(())),
    };
    let (state, _) = create_image_state(
        &workers,
        viewport,
        64 * 1024 * 1024,
        &image,
        ViewTransform::fit(
            PhysicalSize::new(image.width, image.height),
            PhysicalSize::new(viewport.0, viewport.1),
        ),
    )
    .unwrap();
    assert_eq!(
        state.source_peak_nits.to_bits(),
        MEASURED_PEAK_NITS.to_bits(),
        "image state peak {} nits",
        state.source_peak_nits
    );

    let case = OffscreenOutputCase {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        encoding: OutputEncoding::SdrSrgbHardware,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        tolerance: 2.0,
    };
    let patches: Vec<[f64; 4]> = image
        .store
        .coarse_pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| std::array::from_fn(|c| f64::from(pixel[c])))
        .collect();
    let reference = output_reference(case, MEASURED_PEAK_NITS);
    // The 255-nit metadata, 1,000-nit fallback and SDR white each move some
    // patch by more than twice the tolerance, so routing one would fail.
    for wrong_peak in [255.0, 1_000.0, HDR_REFERENCE_WHITE_NITS] {
        let wrong = output_reference(case, wrong_peak);
        assert!(patches.iter().any(|&patch| {
            let (expected, other) = (
                case.codes(reference.transform(patch)),
                case.codes(wrong.transform(patch)),
            );
            (0..3).any(|c| (expected[c] - other[c]).abs() > 2.0 * case.tolerance)
        }));
    }
    let actual = gpu.render(OffscreenRenderRequest {
        color_space: case.color_space,
        format: case.format,
        peak_nits: case.peak_nits,
        background: BackgroundMode::Black,
        source_peak_nits: state.source_peak_nits,
        canonical_pixels: Some(image.store.coarse_pixels()),
        ui_pixel: None,
        tiled_resources: None,
        blur_panels: &[],
    });
    for (pixel, patch) in actual.iter().zip(patches) {
        case.assert_pixel("measured linear peak", pixel, reference.transform(patch));
    }
}

/// Under a panel the image is replaced by its blurred backdrop, whose
/// brightest channel is compressed toward 0.6 of reference white. A fading
/// panel mixes both before tone mapping.
fn assert_frosted_panels_compress_the_backdrop(gpu: &OffscreenTestGpu) {
    const LEVEL: f32 = 4.0;
    const PEAK: f64 = 0.6;
    let compress = |level: f64| level * PEAK / (PEAK + level);
    let panel = |opacity| BlurPanel {
        left: 0.0,
        top: 0.0,
        right: 4.0,
        bottom: 2.0,
        corner_radius: 0.0,
        opacity,
    };
    let case = OffscreenOutputCase {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        encoding: OutputEncoding::SdrSrgbHardware,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        tolerance: 2.0,
    };
    let source_peak_nits = LEVEL * HDR_REFERENCE_WHITE_NITS;
    let reference = output_reference(case, source_peak_nits);
    let grey = |level: f64| reference.transform([level, level, level, 1.0]);
    let uniform = |level: f32, alpha: f32| {
        [level, level, level, alpha]
            .repeat(usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT).unwrap())
    };
    let render = |pixels: &[f32], background, panels: &[BlurPanel]| {
        gpu.render(OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background,
            source_peak_nits,
            canonical_pixels: Some(pixels),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: panels,
        })
    };

    let image = uniform(LEVEL, 1.0);
    let level = f64::from(LEVEL);
    let frosted = render(&image, BackgroundMode::Black, &[panel(1.0)]);
    case.assert_pixel("under the panel", &frosted[2], grey(compress(level)));
    case.assert_pixel("beside the panel", &frosted[5], grey(level));

    let fading = render(&image, BackgroundMode::Black, &[panel(0.5)]);
    let mixed = 0.5 * level + 0.5 * compress(level);
    case.assert_pixel("under a fading panel", &fading[2], grey(mixed));

    // A blurred checkerboard is its mean grey.
    let transparent = uniform(0.0, 0.0);
    let checker = render(&transparent, BackgroundMode::Checkerboard, &[panel(1.0)]);
    case.assert_pixel("over the checkerboard", &checker[2], grey(compress(0.25)));
}

fn output_reference(case: OffscreenOutputCase, source_peak_nits: f32) -> OutputTransform {
    OutputTransform {
        encoding: case.encoding,
        source_peak: SourceIntensityTarget::new(f64::from(source_peak_nits)).unwrap(),
        output_peak: OutputPeak::new(f64::from(case.peak_nits)).unwrap(),
        presentation_white_nits: f64::from(HDR_REFERENCE_WHITE_NITS),
        exposure_stops: 0.0,
    }
}

fn assert_rgba_close(context: &str, actual: [f64; 4], expected: [f64; 4], tolerance: f64) {
    for (channel, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{context} channel {channel}: expected {expected}, got {actual}",
        );
    }
}

#[expect(clippy::too_many_arguments, clippy::too_many_lines)] // The offscreen harness keeps every shader binding and readback step visible to its callers.
fn render_offscreen_scene(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    color_space: SurfaceColorSpace,
    format: TextureFormat,
    output: OutputLuminance,
    background: BackgroundMode,
    exposure_stops: f32,
    source_peak_nits: f32,
    canonical_pixels: Option<&[f32]>,
    ui_pixel: Option<egui::Color32>,
    tiled_resources: Option<&TileCache>,
    blur_panels: &[BlurPanel],
    image_dimensions: (u32, u32),
    viewport_dimensions: (u32, u32),
    view_transform: Option<ViewTransform>,
) -> Vec<[f32; 4]> {
    let (image_width, image_height) = image_dimensions;
    let (viewport_width, viewport_height) = viewport_dimensions;
    let pixel_bytes = match format {
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Rgb10a2Unorm => 4,
        _ => unreachable!("offscreen test used unsupported target format"),
    };
    let bytes_per_row =
        (viewport_width * pixel_bytes).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let candidate = SurfaceCandidate {
        color_space,
        format,
    };
    let rendering_options = RenderingOptions {
        exposure_stops,
        background,
    };
    let coarse_texture = canonical_pixels
        .map_or_else(
            || create_coarse_texture(device, queue, &[0.0; 4], 1, 1),
            |pixels| create_coarse_texture(device, queue, pixels, image_width, image_height),
        )
        .unwrap();
    let image_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    // A new UI layer is transparent until egui draws into it.
    let mut ui_layer = crate::gpu::egui_layer::EguiLayer::new(device, 1, 1);
    if let Some(color) = ui_pixel {
        let size = [viewport_width, viewport_height];
        ui_layer.render(device, queue, egui_frame(size, color), size);
    }
    let has_image = canonical_pixels.is_some() || tiled_resources.is_some();
    // Without the diagnostics pattern, as the app normally builds the pipeline.
    let diagnostics_pattern = false;
    let mut params = shader_parameters(
        test_surface_selection_with_output(candidate, output),
        rendering_options,
        has_image.then_some(image_dimensions),
        source_peak_nits,
        viewport_dimensions,
        view_transform,
        diagnostics_pattern,
    );
    let fallback_tile_cache;
    let selected_tile_cache = if let Some(tile_cache) = tiled_resources {
        params.tiled_image = true;
        params.tile_columns = tile_cache.tile_columns();
        tile_cache
    } else {
        fallback_tile_cache = TileCache::fallback(device);
        &fallback_tile_cache
    };
    let mut presentation = PresentationResources::new(
        device,
        candidate,
        diagnostics_pattern,
        params,
        &PresentationBindings {
            coarse_texture: &coarse_texture,
            tile_cache: selected_tile_cache,
            resampled_texture: &coarse_texture,
            ui_texture: ui_layer.texture(),
            image_sampler: &image_sampler,
        },
    );
    presentation.set_blur_panels(
        queue,
        BlurPanels {
            panels: blur_panels.to_vec(),
            // A small blur keeps the checked pixels away from the edges of
            // the 7x2 image.
            radius: 0.5,
        },
    );
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen color reference target"),
        size: wgpu::Extent3d {
            width: viewport_width,
            height: viewport_height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: candidate.format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("offscreen color reference readback"),
        size: u64::from(bytes_per_row * viewport_height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("offscreen color reference pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&presentation.pipeline);
        pass.set_bind_group(0, &presentation.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(viewport_height),
            },
        },
        wgpu::Extent3d {
            width: viewport_width,
            height: viewport_height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let (sender, receiver) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |result| {
        sender.send(result).unwrap();
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    receiver.recv().unwrap().unwrap();
    let mapped = readback.get_mapped_range(..).unwrap();
    let pixels = decode_readback_row(&mapped, candidate.format, viewport_width);
    drop(mapped);
    readback.unmap();
    pixels
}

/// One egui pass that fills the whole viewport with `color`.
#[expect(clippy::cast_precision_loss)] // A test viewport of a few pixels.
fn egui_frame(size: [u32; 2], color: egui::Color32) -> UiFrame {
    let ctx = egui::Context::default();
    let screen =
        egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(size[0] as f32, size[1] as f32));
    let input = egui::RawInput {
        screen_rect: Some(screen),
        ..egui::RawInput::default()
    };
    let output = ctx.run_ui(input, |ui| {
        // Larger than the screen, so its antialiased edges lie outside.
        ui.painter().rect_filled(screen.expand(4.0), 0.0, color);
    });
    UiFrame {
        primitives: ctx.tessellate(output.shapes, output.pixels_per_point),
        textures_delta: output.textures_delta,
        pixels_per_point: output.pixels_per_point,
    }
}

#[expect(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Packed values are at most ten bits. Decoded sRGB fits f32.
fn decode_readback_row(bytes: &[u8], format: TextureFormat, width: u32) -> Vec<[f32; 4]> {
    let width = width as usize;
    match format {
        TextureFormat::Rgba8UnormSrgb => bytes[..width * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                let encoded =
                    [pixel[0], pixel[1], pixel[2]].map(|channel| f64::from(channel) / 255.0);
                [
                    srgb_eotf(encoded[0]) as f32,
                    srgb_eotf(encoded[1]) as f32,
                    srgb_eotf(encoded[2]) as f32,
                    f32::from(pixel[3]) / 255.0,
                ]
            })
            .collect(),
        TextureFormat::Rgb10a2Unorm => bytes[..width * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                let packed = u32::from_le_bytes(*pixel);
                [
                    (packed & 0x3ff) as f32 / 1_023.0,
                    ((packed >> 10) & 0x3ff) as f32 / 1_023.0,
                    ((packed >> 20) & 0x3ff) as f32 / 1_023.0,
                    ((packed >> 30) & 0x3) as f32 / 3.0,
                ]
            })
            .collect(),
        _ => unreachable!("offscreen test used unsupported readback format"),
    }
}

#[test]
fn gpu_failures_have_actionable_messages() {
    let device_lost = GpuFailure::DeviceLost {
        reason: wgpu::DeviceLostReason::Unknown,
        message: "driver reset".to_owned(),
    };
    assert_eq!(
        device_lost.to_string(),
        "the GPU device was lost (Unknown): driver reset. Restart xl-view"
    );
    assert_eq!(device_lost.category(), "gpu_device_lost");
    let out_of_memory = GpuFailure::OutOfMemory;
    assert!(out_of_memory.to_string().contains("smaller image"));
    assert_eq!(out_of_memory.category(), "gpu_out_of_memory");
    assert_eq!(
        GpuFailure::Validation("bad binding".to_owned()).to_string(),
        "the GPU rejected a rendering operation: bad binding"
    );
    assert_eq!(
        GpuFailure::Internal("queue failure".to_owned()).to_string(),
        "an internal GPU error occurred: queue failure"
    );
}

#[test]
fn gain_map_images_use_their_sdr_base_until_the_surface_is_hdr() {
    assert_eq!(gain_map_rendition(OutputMode::Auto, false), Rendition::Sdr);
    assert_eq!(gain_map_rendition(OutputMode::Auto, true), Rendition::Hdr);
    assert_eq!(gain_map_rendition(OutputMode::Sdr, false), Rendition::Sdr);
    // Forced PQ may start on an SDR surface until Wayland identifies the
    // window's output, but it never stays there.
    assert_eq!(gain_map_rendition(OutputMode::Pq, false), Rendition::Hdr);
    assert_eq!(gain_map_rendition(OutputMode::Pq, true), Rendition::Hdr);
}
