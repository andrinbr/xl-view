//! Binary-internal GPU facade. Stateful renderer ownership remains in
//! [`surface`], pure surface-selection and HDR/output policy live in [`output`],
//! and textual reports live in [`diagnostics`].

mod diagnostics;
mod display_target;
mod egui_layer;
mod hdr_metadata;
mod mip;
mod output;
mod presentation;
mod resampling;
mod surface;
#[cfg(test)]
mod test_utils;
mod tiles;
mod upload;
mod view;

pub use egui_layer::UiFrame;
pub use presentation::BlurPanel;
use std::sync::{Arc, Mutex, MutexGuard};
pub(crate) use surface::{
    DisplayRefresh, GpuInitializationError, GpuOperationError, SurfaceCapabilities,
    gain_map_rendition,
};
pub use surface::{GpuFailure, GpuState, MAX_EXPOSURE_STOPS};
use winit::window::Window;

use crate::cli::{BackgroundMode, OutputMode};

pub(super) type FailureReporter = Arc<dyn Fn(GpuFailure) + Send + Sync>;
pub(super) type DisplayChangeNotifier = Arc<dyn Fn() + Send + Sync>;
pub(super) type WorkReadyNotifier = Arc<dyn Fn() + Send + Sync>;

/// GPU handles and signals that background upload workers share with the renderer.
#[derive(Clone)]
pub(super) struct WorkerContext {
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) work_ready: WorkReadyNotifier,
    // Keeps upload transactions atomic relative to presentation submission, and
    // prevents submission while surface configuration waits for idle.
    pub(super) submission_lock: Arc<Mutex<()>>,
}

/// Startup options that configure the renderer.
#[derive(Clone, Copy, Debug)]
pub(super) struct GpuOptions {
    pub(super) output_mode: OutputMode,
    pub(super) background: BackgroundMode,
    /// `--diagnostics`: shows the BT.2111 pattern until an image loads and
    /// enables diagnostic reports.
    pub(super) diagnostics: bool,
    pub(super) memory_limit_bytes: u64,
}

/// Callbacks through which the renderer reaches the application event loop.
pub(super) struct GpuCallbacks {
    pub(super) report_failure: FailureReporter,
    pub(super) work_ready: WorkReadyNotifier,
    pub(super) display_changed: DisplayChangeNotifier,
}

/// Locks `mutex`, recovering the guard if another thread panicked while holding it.
fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(super) fn create_fullscreen_render_pipeline(
    device: &wgpu::Device,
    label: &str,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    constants: &[(&str, f64)],
) -> wgpu::RenderPipeline {
    let compilation_options = wgpu::PipelineCompilationOptions {
        constants,
        ..Default::default()
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: compilation_options.clone(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options,
            targets: &[Some(target_format.into())],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(target_os = "linux")]
const BACKEND: wgpu::Backends = wgpu::Backends::VULKAN;
#[cfg(target_os = "linux")]
const BACKEND_UNAVAILABLE_MESSAGE: &str = "Vulkan is unavailable: the Vulkan loader, driver, or a compatible GPU adapter could not be found. Install or update the GPU vendor's Vulkan-capable driver";

// Windows uses DirectX 12 because some drivers, such as Qualcomm's, offer
// BT.2100 PQ output only through DirectX 12.
#[cfg(target_os = "windows")]
const BACKEND: wgpu::Backends = wgpu::Backends::DX12;
#[cfg(target_os = "windows")]
const BACKEND_UNAVAILABLE_MESSAGE: &str = "DirectX 12 is unavailable: no compatible GPU adapter could be found. Install or update the GPU driver and Windows";

#[cfg(target_os = "macos")]
const BACKEND: wgpu::Backends = wgpu::Backends::METAL;
#[cfg(target_os = "macos")]
const BACKEND_UNAVAILABLE_MESSAGE: &str = "Metal is unavailable: no compatible GPU adapter could be found. Update macOS and verify that this Mac supports Metal";

/// Creates an instance for this platform's backend.
fn create_instance(mut descriptor: wgpu::InstanceDescriptor) -> wgpu::Instance {
    descriptor.backends = BACKEND;
    // Indirect draw and dispatch validation compiles two compute pipelines when
    // the device is created. XL-View and egui make no indirect calls.
    descriptor
        .flags
        .remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    // The default compiler setting looks for dxcompiler.dll, which Windows does
    // not ship, so the search reaches the current folder and PATH. FXC ships in
    // System32, which Windows searches before both.
    #[cfg(target_os = "windows")]
    {
        descriptor.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
    }
    wgpu::Instance::new(descriptor)
}

pub(super) fn initialize(
    descriptor: wgpu::InstanceDescriptor,
    window: &Arc<dyn Window>,
    options: GpuOptions,
    callbacks: GpuCallbacks,
) -> Result<GpuState, GpuInitializationError> {
    surface::initialize(
        create_instance(descriptor),
        Arc::clone(window),
        options,
        callbacks,
    )
}
