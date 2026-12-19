use wgpu::util::DeviceExt;

use super::output::{SurfaceCandidate, is_hdr_color_space};
use super::tiles::TileCache;

const PARAM_BUFFER_USAGE: wgpu::BufferUsages =
    wgpu::BufferUsages::UNIFORM.union(wgpu::BufferUsages::COPY_DST);
const PRESENTATION_PARAM_WORD_COUNT: usize = 20;
/// The sidebar, the toolbar and the toast. Matches `MAX_BLUR_PANELS` in
/// presentation.wgsl.
pub(super) const MAX_BLUR_PANELS: usize = 3;
const BLUR_PANEL_WORD_COUNT: usize = 4 + 8 * MAX_BLUR_PANELS;

/// What the presentation shader draws, matching the WGSL `CONTENT_*` constants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ContentMode {
    EmptyState = 0,
    DiagnosticsPattern = 1,
    DecodedImage = 2,
}

/// Named CPU representation of the WGSL `Params` uniform.
///
/// [`Self::to_words`] is the single source of truth for the cross-language
/// field order and representation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PresentationParams {
    pub(super) content_mode: ContentMode,
    pub(super) background_mode: u32,
    pub(super) presentation_white_nits: f32,
    pub(super) effective_source_peak_nits: f32,
    pub(super) output_peak_nits: f32,
    pub(super) exposure_scale: f32,
    pub(super) effective_source_peak_pq: f32,
    pub(super) output_peak_pq: f32,
    pub(super) viewport_width: u32,
    pub(super) viewport_height: u32,
    pub(super) image_width: u32,
    pub(super) image_height: u32,
    pub(super) view_center_x: f32,
    pub(super) view_center_y: f32,
    pub(super) view_scale: f32,
    pub(super) tiled_image: bool,
    pub(super) tile_size: u32,
    pub(super) tile_columns: u32,
    pub(super) tile_gutter: u32,
    pub(super) resampled_viewport: bool,
}

impl PresentationParams {
    fn to_words(self) -> [u32; PRESENTATION_PARAM_WORD_COUNT] {
        [
            self.content_mode as u32,
            self.background_mode,
            self.presentation_white_nits.to_bits(),
            self.effective_source_peak_nits.to_bits(),
            self.output_peak_nits.to_bits(),
            self.exposure_scale.to_bits(),
            self.effective_source_peak_pq.to_bits(),
            self.output_peak_pq.to_bits(),
            self.viewport_width,
            self.viewport_height,
            self.image_width,
            self.image_height,
            self.view_center_x.to_bits(),
            self.view_center_y.to_bits(),
            self.view_scale.to_bits(),
            u32::from(self.tiled_image),
            self.tile_size,
            self.tile_columns,
            self.tile_gutter,
            u32::from(self.resampled_viewport),
        ]
    }

    pub(super) fn to_ne_bytes(self) -> [[u8; 4]; PRESENTATION_PARAM_WORD_COUNT] {
        self.to_words().map(u32::to_ne_bytes)
    }
}

/// A rounded rectangle of UI, in physical pixels, that frosts the image
/// behind it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlurPanel {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub corner_radius: f32,
    /// Fades the blur together with its panel.
    pub opacity: f32,
}

/// CPU representation of the WGSL `BlurPanels` uniform.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct BlurPanels {
    /// At most [`MAX_BLUR_PANELS`] are drawn. Extra panels are dropped.
    pub(super) panels: Vec<BlurPanel>,
    /// In physical pixels.
    pub(super) radius: f32,
}

impl BlurPanels {
    fn to_words(&self) -> [u32; BLUR_PANEL_WORD_COUNT] {
        let mut words = [0; BLUR_PANEL_WORD_COUNT];
        let panels = &self.panels[..self.panels.len().min(MAX_BLUR_PANELS)];
        words[0] = u32::try_from(panels.len()).expect("at most three blur panels");
        words[1] = self.radius.to_bits();
        // Words 2 and 3 are padding. WGSL starts the arrays at a multiple of
        // 16 bytes.
        for (index, panel) in panels.iter().enumerate() {
            let bounds = 4 + index * 4;
            let shape = 4 + (MAX_BLUR_PANELS + index) * 4;
            words[bounds..bounds + 4].copy_from_slice(&[
                panel.left.to_bits(),
                panel.top.to_bits(),
                panel.right.to_bits(),
                panel.bottom.to_bits(),
            ]);
            words[shape] = panel.corner_radius.to_bits();
            words[shape + 1] = panel.opacity.clamp(0.0, 1.0).to_bits();
        }
        words
    }

    fn to_ne_bytes(&self) -> [[u8; 4]; BLUR_PANEL_WORD_COUNT] {
        self.to_words().map(u32::to_ne_bytes)
    }
}

pub(super) struct PresentationResources {
    pub(super) pipeline: wgpu::RenderPipeline,
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) params_buffer: wgpu::Buffer,
    blur_panels_buffer: wgpu::Buffer,
    blur_panels: BlurPanels,
}

/// The textures and sampler the presentation shader reads, one per binding.
pub(super) struct PresentationBindings<'a> {
    pub(super) coarse_texture: &'a wgpu::Texture,
    pub(super) tile_cache: &'a TileCache,
    pub(super) resampled_texture: &'a wgpu::Texture,
    pub(super) ui_texture: &'a wgpu::Texture,
    pub(super) image_sampler: &'a wgpu::Sampler,
}

impl PresentationResources {
    pub(super) fn new(
        device: &wgpu::Device,
        candidate: SurfaceCandidate,
        diagnostics_pattern: bool,
        params: PresentationParams,
        bindings: &PresentationBindings<'_>,
    ) -> Self {
        let pipeline = create_presentation_pipeline(device, candidate, diagnostics_pattern);
        let params = params.to_ne_bytes();
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("presentation parameters"),
            contents: params.as_flattened(),
            usage: PARAM_BUFFER_USAGE,
        });
        let blur_panels = BlurPanels::default();
        let blur_panels_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("presentation blur panels"),
            contents: blur_panels.to_ne_bytes().as_flattened(),
            usage: PARAM_BUFFER_USAGE,
        });
        let bind_group = create_presentation_bind_group(
            device,
            &pipeline,
            &params_buffer,
            &blur_panels_buffer,
            bindings,
        );
        Self {
            pipeline,
            bind_group,
            params_buffer,
            blur_panels_buffer,
            blur_panels,
        }
    }

    /// Uploads the panels when they changed. Returns whether they did.
    pub(super) fn set_blur_panels(&mut self, queue: &wgpu::Queue, blur_panels: BlurPanels) -> bool {
        if blur_panels == self.blur_panels {
            return false;
        }
        queue.write_buffer(
            &self.blur_panels_buffer,
            0,
            blur_panels.to_ne_bytes().as_flattened(),
        );
        self.blur_panels = blur_panels;
        true
    }

    pub(super) fn rebuild_bind_group(
        &mut self,
        device: &wgpu::Device,
        bindings: &PresentationBindings<'_>,
    ) {
        self.bind_group = create_presentation_bind_group(
            device,
            &self.pipeline,
            &self.params_buffer,
            &self.blur_panels_buffer,
            bindings,
        );
    }

    pub(super) fn rebuild_pipeline(
        &mut self,
        device: &wgpu::Device,
        candidate: SurfaceCandidate,
        diagnostics_pattern: bool,
        bindings: &PresentationBindings<'_>,
    ) {
        self.pipeline = create_presentation_pipeline(device, candidate, diagnostics_pattern);
        self.rebuild_bind_group(device, bindings);
    }
}

fn presentation_shader_source() -> String {
    [
        include_str!("shaders/color_transform.wgsl"),
        include_str!("shaders/test_pattern.wgsl"),
        include_str!("shaders/dither.wgsl"),
        include_str!("shaders/presentation.wgsl"),
    ]
    .join("\n")
}

fn create_presentation_pipeline(
    device: &wgpu::Device,
    candidate: SurfaceCandidate,
    diagnostics_pattern: bool,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("presentation shader"),
        source: wgpu::ShaderSource::Wgsl(presentation_shader_source().into()),
    });
    super::create_fullscreen_render_pipeline(
        device,
        "presentation pipeline",
        &shader,
        candidate.format,
        &presentation_constants(candidate, diagnostics_pattern),
    )
}

/// The values of the presentation shader's `override` constants.
fn presentation_constants(
    candidate: SurfaceCandidate,
    diagnostics_pattern: bool,
) -> [(&'static str, f64); 2] {
    [
        (
            "PQ_OUTPUT",
            f64::from(is_hdr_color_space(candidate.color_space)),
        ),
        ("DIAGNOSTICS_PATTERN", f64::from(diagnostics_pattern)),
    ]
}

fn create_presentation_bind_group(
    device: &wgpu::Device,
    pipeline: &wgpu::RenderPipeline,
    params_buffer: &wgpu::Buffer,
    blur_panels_buffer: &wgpu::Buffer,
    bindings: &PresentationBindings<'_>,
) -> wgpu::BindGroup {
    let PresentationBindings {
        coarse_texture,
        tile_cache,
        resampled_texture,
        ui_texture,
        image_sampler,
    } = *bindings;
    let bind_group_layout = pipeline.get_bind_group_layout(0);
    let coarse_view = coarse_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let ui_view = ui_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let resampled_view = resampled_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let tile_view = tile_cache
        .texture()
        .create_view(&wgpu::TextureViewDescriptor {
            label: Some("canonical high-resolution tile-cache view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("presentation bind group"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&coarse_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(image_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&ui_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&tile_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: tile_cache.mapping_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&resampled_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: blur_panels_buffer.as_entire_binding(),
            },
        ],
    })
}

#[cfg(test)]
mod tests;
