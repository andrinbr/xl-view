//! Draws egui into a texture the size of the window. The presentation
//! shader then puts it on top of the image, with UI white at the presentation
//! white, limited to the output peak.

use egui_wgpu::{Renderer, RendererOptions, ScreenDescriptor};

/// egui blends its sRGB-encoded colors as they are, like in any egui app.
/// The presentation shader turns them into linear light in `ui_input`.
pub(super) const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// One tessellated egui pass.
pub struct UiFrame {
    pub primitives: Vec<egui::ClippedPrimitive>,
    pub textures_delta: egui::TexturesDelta,
    pub pixels_per_point: f32,
}

pub(super) struct EguiLayer {
    renderer: Renderer,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl EguiLayer {
    pub(super) fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let (texture, view) = create_target(device, width, height);
        Self {
            renderer: Renderer::new(device, FORMAT, RendererOptions::default()),
            texture,
            view,
        }
    }

    /// The texture to bind as `ui_texture`.
    pub(super) fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Renders one egui pass. Returns `true` when the target was recreated,
    /// so the presentation bind group must be rebuilt.
    pub(super) fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut frame: UiFrame,
        size: [u32; 2],
    ) -> bool {
        let resized =
            self.texture.width() != size[0].max(1) || self.texture.height() != size[1].max(1);
        if resized {
            (self.texture, self.view) = create_target(device, size[0], size[1]);
        }
        for (id, deltas) in &frame.textures_delta.set {
            for delta in deltas {
                self.renderer.update_texture(device, queue, *id, delta);
            }
        }
        let screen = ScreenDescriptor {
            size_in_pixels: size,
            pixels_per_point: frame.pixels_per_point,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("egui"),
        });
        let mut commands =
            self.renderer
                .update_buffers(device, queue, &mut encoder, &frame.primitives, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            self.renderer
                .render(&mut pass.forget_lifetime(), &frame.primitives, &screen);
        }
        commands.push(encoder.finish());
        queue.submit(commands);
        for id in &frame.textures_delta.free {
            self.renderer.free_texture(id);
        }
        // egui asserts that every delta it hands out was dealt with.
        frame.textures_delta.clear();
        resized
    }
}

fn create_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("egui UI"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}
