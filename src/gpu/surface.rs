//! Stateful GPU renderer: adapter/device and surface lifecycle, textures,
//! presentation resources, and submission. Pure output policy and textual
//! reports are delegated to [`super::output`] and [`super::diagnostics`].

use std::error::Error;
use std::fmt;
use std::io;
use std::sync::{Arc, Mutex};

use winit::dpi::PhysicalSize;
use winit::window::Window;

use super::diagnostics::{self, ImageDiagnostics, ImageWorkDiagnostics};
#[cfg(target_os = "linux")]
use super::display_target::HdrUnavailableReason;
use super::display_target::{DisplayTargetProvider, HdrTarget, OutputLuminance};
use super::egui_layer::{EguiLayer, UiFrame};
use super::hdr_metadata::{self, HdrMetadata, HdrSurface, SignalStatus};
use super::mip::{create_rgba16f_texture, mip_level_count, rgba16f_texture_budget_bytes};
#[cfg(test)]
use super::output::SurfaceCandidate;
use super::output::{
    RenderingOptions, SurfaceOutputError, SurfaceSelection, is_hdr_color_space,
    select_required_surface, surface_configuration,
};
use super::presentation::{
    BlurPanel, BlurPanels, ContentMode, PresentationBindings, PresentationParams,
    PresentationResources,
};
use super::resampling::{ViewportResampler, required_resampling_gpu_bytes};
#[cfg(test)]
use super::tiles::maximum_capacity;
use super::tiles::{TileCache, tile_texture_extent, working_set_capacity};
use super::upload::upload_staging_buffer_bytes;
use super::view::ViewTransform;
use super::{
    FailureReporter, GpuCallbacks, GpuOptions, NativeBackend, WorkerContext, lock_unpoisoned,
};
use crate::cli::{BackgroundMode, OutputMode};
use xl_view::color::{HDR_REFERENCE_WHITE_NITS, PQ_PEAK_NITS, pq_oetf};
use xl_view::decode::{DecodedImage, DecodedTileStore, Rendition, TILE_GUTTER, TILE_SIZE};
use xl_view::units::{BYTES_PER_MIB, bytes_to_mib};

// Mirrored by HLG_PATTERN_SOURCE_PEAK_NITS in presentation.wgsl.
const HLG_PATTERN_SOURCE_PEAK_NITS: f32 = 1_000.0;
const FALLBACK_IMAGE_GPU_BYTES: u64 = 8;
const FALLBACK_UPLOAD_STAGING_BUFFER_BYTES: usize = 256;
/// The limit for exposure in both directions, for the keys and the slider.
/// PQ's maximum of 10,000 nits is 5.6 stops above SDR white, so -6 stops
/// brings any highlight down to SDR white.
pub const MAX_EXPOSURE_STOPS: f32 = 6.0;
#[derive(Debug)]
pub enum GpuFailure {
    DeviceLost {
        reason: wgpu::DeviceLostReason,
        message: String,
    },
    OutOfMemory,
    Internal(String),
    Validation(String),
}

impl fmt::Display for GpuFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceLost { reason, message } if message.is_empty() => {
                write!(formatter, "the GPU device was lost ({reason:?}). Restart xl-view")
            }
            Self::DeviceLost { reason, message } => {
                write!(formatter, "the GPU device was lost ({reason:?}): {message}. Restart xl-view")
            }
            Self::OutOfMemory => formatter.write_str(
                "the GPU ran out of memory. Close other GPU-intensive applications or open a smaller image",
            ),
            Self::Internal(message) => write!(formatter, "an internal GPU error occurred: {message}"),
            Self::Validation(message) => {
                write!(formatter, "the GPU rejected a rendering operation: {message}")
            }
        }
    }
}

impl Error for GpuFailure {}

impl GpuFailure {
    pub const fn category(&self) -> &'static str {
        match self {
            Self::DeviceLost { .. } => "gpu_device_lost",
            Self::OutOfMemory => "gpu_out_of_memory",
            Self::Internal(_) => "gpu_internal",
            Self::Validation(_) => "gpu_validation",
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum GpuInitializationError {
    #[error("{message} ({source})")]
    BackendUnavailable {
        message: &'static str,
        #[source]
        source: wgpu::RequestAdapterError,
    },

    #[error(transparent)]
    OutputUnavailable(#[from] SurfaceOutputError),

    #[error("failed to create the GPU presentation surface: {0}")]
    SurfaceCreation(#[source] wgpu::CreateSurfaceError),

    #[error("failed to create the GPU device: {0}")]
    DeviceCreation(#[source] Box<dyn Error>),
}

impl GpuInitializationError {
    pub(crate) fn backend_unavailable(
        message: &'static str,
        source: wgpu::RequestAdapterError,
    ) -> Self {
        Self::BackendUnavailable { message, source }
    }

    pub(crate) const fn category(&self) -> &'static str {
        match self {
            Self::BackendUnavailable { .. } => "gpu_backend_unavailable",
            Self::OutputUnavailable(_) => "gpu_output_unavailable",
            Self::SurfaceCreation(_) | Self::DeviceCreation(_) => "gpu_initialization",
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum GpuOperationError {
    #[error(transparent)]
    ImageResources(#[from] io::Error),

    #[error(transparent)]
    OutputUnavailable(#[from] SurfaceOutputError),

    #[error(transparent)]
    SurfaceCreation(#[from] wgpu::CreateSurfaceError),

    #[error("surface texture acquisition failed validation")]
    SurfaceValidation,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct DisplayRefresh {
    pub(crate) render_changed: bool,
    pub(crate) target_changed: bool,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct RenderOutcome {
    pub(crate) display_refresh: DisplayRefresh,
    pub(crate) presented: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SurfaceCapabilities {
    Unchanged,
    MayHaveChanged,
}

/// Shader-visible resources that exist for both the empty and loaded states.
///
/// The fallback state owns one set because every presentation bind group must
/// remain complete before an image is installed. Replacing that state drops
/// the fallback allocations.
struct ImageBindings {
    coarse_texture: wgpu::Texture,
    tile_cache: TileCache,
    viewport_resampler: ViewportResampler,
}

impl ImageBindings {
    fn presentation<'a>(
        &'a self,
        ui_texture: &'a wgpu::Texture,
        image_sampler: &'a wgpu::Sampler,
    ) -> PresentationBindings<'a> {
        PresentationBindings {
            coarse_texture: &self.coarse_texture,
            tile_cache: &self.tile_cache,
            resampled_texture: self.viewport_resampler.texture(),
            ui_texture,
            image_sampler,
        }
    }
}

/// All mutable GPU state derived from one installed decoded image.
///
/// Replacing this value commits the store, dimensions, view, bindings, HDR
/// source properties, and accounting together, so none can refer to different
/// image generations.
struct ImageState {
    bindings: ImageBindings,
    store: Arc<DecodedTileStore>,
    dimensions: (u32, u32),
    view_transform: ViewTransform,
    source_peak_nits: f32,
    base_gpu_budget_bytes: u64,
    coarse_gpu_bytes: u64,
    resampling_memory_shortfall_warned: bool,
    cpu_storage_bytes: usize,
    upload_staging_buffer_bytes: usize,
    coarse_mip_levels: u32,
}

impl ImageState {
    fn gpu_budget_bytes(&self) -> u64 {
        self.base_gpu_budget_bytes
            .saturating_add(self.bindings.viewport_resampler.gpu_bytes())
    }
}

enum ImageResources {
    Fallback(ImageBindings),
    Loaded(ImageState),
}

impl ImageResources {
    const fn bindings(&self) -> &ImageBindings {
        match self {
            Self::Fallback(bindings) => bindings,
            Self::Loaded(image) => &image.bindings,
        }
    }

    const fn loaded(&self) -> Option<&ImageState> {
        match self {
            Self::Fallback(_) => None,
            Self::Loaded(image) => Some(image),
        }
    }

    const fn loaded_mut(&mut self) -> Option<&mut ImageState> {
        match self {
            Self::Fallback(_) => None,
            Self::Loaded(image) => Some(image),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResamplingReservation {
    NotRequired,
    Reserved(u64),
    Insufficient { required: u64, available: u64 },
}

/// A fully validated image transition whose remaining commit steps are infallible.
///
/// Preparation only borrows the renderer, so a failure drops staged resources
/// without disturbing the currently installed image or surface selection.
struct PreparedImageInstall {
    image: ImageState,
    resampling_reservation: ResamplingReservation,
    surface_selection: SurfaceSelection,
}

impl ResamplingReservation {
    const fn bytes(self) -> u64 {
        match self {
            Self::Reserved(bytes) => bytes,
            Self::NotRequired | Self::Insufficient { .. } => 0,
        }
    }
}

pub struct GpuState {
    adapter: wgpu::Adapter,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    display_target_provider: DisplayTargetProvider,
    instance: wgpu::Instance,
    output_mode: OutputMode,
    rendering_options: RenderingOptions,
    queue: wgpu::Queue,
    surface: HdrSurface<'static>,
    presentation: PresentationResources,
    image: ImageResources,
    egui_layer: EguiLayer,
    image_sampler: wgpu::Sampler,
    hdr_metadata_status: SignalStatus,
    gpu_memory_limit_bytes: u64,
    diagnostics_pattern: bool,
    workers: WorkerContext,
    selection: SurfaceSelection,
    #[cfg(target_os = "linux")]
    monitor_name: Option<String>,
    window: Arc<dyn Window>,
}

/// What the output shows, for the status line at the top of the sidebar.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OutputStatus {
    pub hdr: bool,
    /// Shown beside the HDR or SDR badge: the peak, or why HDR is off.
    pub detail: String,
    /// A problem with the HDR output.
    pub problem: Option<String>,
}

#[expect(clippy::too_many_lines)] // Keeps surface/device/metadata initialization in one fallible transaction.
pub(super) fn initialize(
    instance: &wgpu::Instance,
    backend: NativeBackend,
    window: Arc<dyn Window>,
    options: GpuOptions,
    callbacks: GpuCallbacks,
) -> Result<GpuState, GpuInitializationError> {
    let GpuOptions {
        output_mode,
        background,
        diagnostics: diagnostics_pattern,
        memory_limit_bytes: gpu_memory_limit_bytes,
    } = options;
    let rendering_options = RenderingOptions {
        exposure_stops: 0.0,
        background,
    };
    let GpuCallbacks {
        report_failure,
        work_ready: notify_work_ready,
        display_changed: notify_display_changed,
    } = callbacks;
    let surface = instance
        .create_surface(Arc::clone(&window))
        .map_err(GpuInitializationError::SurfaceCreation)?;
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: Some(&surface),
        ..Default::default()
    }))
    .map_err(|source| {
        GpuInitializationError::backend_unavailable(backend.unavailable_message(), source)
    })?;
    let display_target_provider = DisplayTargetProvider::new(notify_display_changed);
    #[cfg(target_os = "linux")]
    let monitor_name = current_monitor_name(window.as_ref());
    #[cfg(target_os = "linux")]
    let display_target = display_target_provider.target(monitor_name.as_deref());
    #[cfg(not(target_os = "linux"))]
    let display_target = display_target_provider.target(&surface.display_hdr_info(&adapter));
    let capabilities = surface.get_capabilities(&adapter);
    let selection = select_surface_with_wayland_bootstrap(
        &capabilities.format_capabilities,
        output_mode,
        display_target,
        #[cfg(target_os = "linux")]
        monitor_name.as_deref(),
    )?;
    let candidate = selection.candidate();
    let device_descriptor = viewer_device_descriptor();
    let (device, queue, mut surface) = pollster::block_on(hdr_metadata::request_device(
        &adapter,
        &device_descriptor,
        surface,
    ))
    .map_err(|error| GpuInitializationError::DeviceCreation(Box::new(error)))?;
    install_failure_callbacks(&device, report_failure);
    let size = window.surface_size();
    let config = surface_configuration(candidate, size);
    let hdr_metadata_status = surface.configure(&config, output_hdr_metadata(selection));
    let adapter_info = adapter.get_info();
    tracing::info!(
        adapter = %adapter_info.name,
        device_type = ?adapter_info.device_type,
        backend = ?adapter_info.backend,
        initial_surface_format = ?candidate.format,
        initial_color_space = ?candidate.color_space,
        metadata_status = %hdr_metadata_status,
        "GPU surface initialized"
    );

    let coarse_texture = create_coarse_texture(&device, &queue, &[0.0; 4], 1, 1)
        .expect("a one-pixel coarse-preview fallback texture must fit");
    let tile_cache = TileCache::fallback(&device);
    let viewport_resampler = ViewportResampler::fallback(&device, 0);
    let fallback_image_bindings = ImageBindings {
        coarse_texture,
        tile_cache,
        viewport_resampler,
    };
    let egui_layer = EguiLayer::new(&device, config.width, config.height);
    let image_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("image linear sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    let submission_lock = Arc::new(Mutex::new(()));
    let params = shader_parameters(
        selection,
        rendering_options,
        None,
        unloaded_source_peak_nits(diagnostics_pattern),
        (config.width, config.height),
        None,
        diagnostics_pattern,
    );
    let presentation = PresentationResources::new(
        &device,
        candidate.format,
        params,
        &fallback_image_bindings.presentation(egui_layer.texture(), &image_sampler),
    );

    let workers = WorkerContext {
        device: device.clone(),
        queue: queue.clone(),
        work_ready: notify_work_ready,
        submission_lock,
    };
    Ok(GpuState {
        adapter,
        config,
        device,
        display_target_provider,
        instance: instance.clone(),
        output_mode,
        rendering_options,
        queue,
        surface,
        presentation,
        image: ImageResources::Fallback(fallback_image_bindings),
        egui_layer,
        image_sampler,
        hdr_metadata_status,
        gpu_memory_limit_bytes,
        diagnostics_pattern,
        workers,
        selection,
        #[cfg(target_os = "linux")]
        monitor_name,
        window,
    })
}

fn select_surface_with_wayland_bootstrap(
    capabilities: &[wgpu::SurfaceFormatCapabilities],
    output_mode: OutputMode,
    display_target: HdrTarget,
    #[cfg(target_os = "linux")] monitor_name: Option<&str>,
) -> Result<SurfaceSelection, SurfaceOutputError> {
    #[cfg(target_os = "linux")]
    if output_mode == OutputMode::Pq
        && monitor_name.is_none()
        && display_target == Err(HdrUnavailableReason::OutputUnmatched)
    {
        // A new Wayland surface has no wl_output association until its first
        // commit. On multi-output systems that makes strict PQ selection
        // impossible during synchronous GPU initialization. Configure an sRGB
        // bootstrap surface so the compositor can identify the output. The
        // next display refresh then re-runs strict PQ selection before the
        // startup diagnostics report is emitted.
        tracing::debug!("waiting for Wayland to identify the window output before selecting PQ");
        return select_required_surface(capabilities, OutputMode::Sdr, display_target);
    }
    select_required_surface(capabilities, output_mode, display_target)
}

#[cfg(target_os = "linux")]
fn current_monitor_name(window: &dyn Window) -> Option<String> {
    window
        .current_monitor()
        .and_then(|monitor| monitor.name().map(Into::into))
}

fn viewer_device_descriptor() -> wgpu::DeviceDescriptor<'static> {
    let mut descriptor = wgpu::DeviceDescriptor::default();
    descriptor.required_features |= wgpu::Features::CLEAR_TEXTURE;
    descriptor.memory_hints = wgpu::MemoryHints::MemoryUsage;
    descriptor
}

fn output_hdr_metadata(selection: SurfaceSelection) -> Option<HdrMetadata> {
    is_hdr_color_space(selection.candidate().color_space)
        .then(|| HdrMetadata::display_mapped_bt2020(selection.output_luminance().peak_nits))
}

fn install_failure_callbacks(device: &wgpu::Device, report_failure: FailureReporter) {
    let report_device_loss = Arc::clone(&report_failure);
    device.set_device_lost_callback(move |reason, message| {
        report_device_loss(GpuFailure::DeviceLost { reason, message });
    });

    device.on_uncaptured_error(Arc::new(move |error| {
        let failure = match error {
            wgpu::Error::OutOfMemory { .. } => GpuFailure::OutOfMemory,
            wgpu::Error::Internal { description, .. } => GpuFailure::Internal(description),
            wgpu::Error::Validation { description, .. } => GpuFailure::Validation(description),
        };
        report_failure(failure);
    }));
}

fn create_coarse_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pixels: &[f32],
    width: u32,
    height: u32,
) -> Result<wgpu::Texture, io::Error> {
    create_rgba16f_texture(
        device,
        queue,
        pixels,
        width,
        height,
        mip_level_count(width, height),
        "coarse premultiplied linear BT.2020 preview",
    )
}

/// The rendition gain map images are shown in: their SDR image unless the
/// surface is HDR. `--output pq` ends on an HDR surface or fails, so it
/// need not wait for one, not even before the surface exists.
pub(crate) const fn gain_map_rendition(output_mode: OutputMode, hdr_surface: bool) -> Rendition {
    if hdr_surface || matches!(output_mode, OutputMode::Pq) {
        Rendition::Hdr
    } else {
        Rendition::Sdr
    }
}

const fn unloaded_source_peak_nits(diagnostics_pattern: bool) -> f32 {
    if diagnostics_pattern {
        HLG_PATTERN_SOURCE_PEAK_NITS
    } else {
        HDR_REFERENCE_WHITE_NITS
    }
}

impl GpuState {
    fn source_peak_nits(&self) -> f32 {
        self.image.loaded().map_or_else(
            || unloaded_source_peak_nits(self.diagnostics_pattern),
            |image| image.source_peak_nits,
        )
    }

    pub fn is_hdr_surface(&self) -> bool {
        is_hdr_color_space(self.selection.candidate().color_space)
    }

    /// The rendition gain map images are shown in on the current surface.
    pub fn gain_map_rendition(&self) -> Rendition {
        gain_map_rendition(self.output_mode, self.is_hdr_surface())
    }

    pub fn image_gpu_budget_bytes(&self) -> u64 {
        self.image
            .loaded()
            .map_or(FALLBACK_IMAGE_GPU_BYTES, ImageState::gpu_budget_bytes)
    }

    pub fn output_status(&self) -> OutputStatus {
        // Only Linux sends HDR metadata. Without it the compositor may tone
        // map the image a second time.
        #[cfg(target_os = "linux")]
        let metadata_failed = is_hdr_color_space(self.selection.candidate().color_space)
            && matches!(
                self.hdr_metadata_status,
                SignalStatus::Unsupported | SignalStatus::SurfaceUnavailable
            );
        #[cfg(not(target_os = "linux"))]
        let metadata_failed = false;
        output_status(self.selection, self.output_mode, metadata_failed)
    }

    /// Draws a UI pass, when it looks different from the last one, and
    /// frosts the image behind its panels with a blur `blur_radius` physical
    /// pixels wide. Returns whether either changed, so the window needs a
    /// redraw.
    pub fn render_ui(
        &mut self,
        frame: Option<UiFrame>,
        panels: Vec<BlurPanel>,
        blur_radius: f32,
    ) -> bool {
        let mut changed = self.presentation.set_blur_panels(
            &self.queue,
            BlurPanels {
                panels,
                radius: blur_radius,
            },
        );
        if let Some(frame) = frame {
            let size = [self.config.width, self.config.height];
            // Every submission holds this lock, so that none splits a
            // worker's upload.
            let resized = {
                let _submission_guard = lock_unpoisoned(&self.workers.submission_lock);
                self.egui_layer
                    .render(&self.device, &self.queue, frame, size)
            };
            if resized {
                self.rebuild_image_bind_group();
            }
            changed = true;
        }
        changed
    }

    fn prepare_image_install(
        &self,
        image: &DecodedImage,
        preserve_view: bool,
    ) -> Result<PreparedImageInstall, GpuOperationError> {
        let width = image.width;
        let height = image.height;
        let view_transform = self
            .image
            .loaded()
            .filter(|loaded| preserve_view && loaded.dimensions == (width, height))
            .map_or_else(
                || {
                    ViewTransform::fit(
                        PhysicalSize::new(width, height),
                        PhysicalSize::new(self.config.width, self.config.height),
                    )
                },
                |loaded| loaded.view_transform,
            );
        let (image_state, resampling_reservation) = create_image_state(
            &self.workers,
            (self.config.width, self.config.height),
            self.gpu_memory_limit_bytes,
            image,
            view_transform,
        )?;
        let surface_selection = self.select_surface()?;
        Ok(PreparedImageInstall {
            image: image_state,
            resampling_reservation,
            surface_selection,
        })
    }

    fn commit_image_install(&mut self, prepared: PreparedImageInstall) {
        let PreparedImageInstall {
            image,
            resampling_reservation,
            surface_selection,
        } = prepared;
        self.image = ImageResources::Loaded(image);
        self.note_resampling_reservation(
            (self.config.width, self.config.height),
            resampling_reservation,
        );
        if let Some(image) = self.image.loaded_mut() {
            image
                .bindings
                .tile_cache
                .request_view(&self.queue, image.view_transform);
        }
        // The bind group must point at the new image's textures, which covers
        // any resampled texture too, so the "binding changed" result is not
        // needed. A format change below rebuilds it once more with the new
        // pipeline, which is cheap.
        let _ = self.request_resampling();
        self.rebuild_image_bind_group();
        // The new image needs fresh uniforms even when the output is unchanged.
        if !self.apply_surface_selection(
            surface_selection,
            "display target changed while loading image",
        ) {
            self.update_params();
        }
    }

    /// Installs `image`. With `preserve_view`, an image of the same size as
    /// the one shown keeps its zoom and pan instead of being fitted again.
    pub fn set_image(
        &mut self,
        image: &Arc<DecodedImage>,
        preserve_view: bool,
    ) -> Result<(), GpuOperationError> {
        let prepared = self.prepare_image_install(image, preserve_view)?;
        self.commit_image_install(prepared);
        self.window.request_redraw();
        Ok(())
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) -> Result<(), GpuOperationError> {
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }

        self.config.width = size.width;
        self.config.height = size.height;
        if let Some(image) = self.image.loaded_mut() {
            image.view_transform.set_viewport(size);
        }
        self.request_view_work();
        self.reconfigure("window resized")?;
        Ok(())
    }

    pub fn scale_factor_changed(
        &mut self,
        size: PhysicalSize<u32>,
        scale_factor: f64,
    ) -> Result<(), GpuOperationError> {
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        self.config.width = size.width;
        self.config.height = size.height;
        if let Some(image) = self.image.loaded_mut() {
            image.view_transform.set_viewport(size);
            image.view_transform.set_scale_factor(scale_factor);
        }
        self.request_view_work();
        self.reconfigure("window scale factor changed")?;
        Ok(())
    }

    pub fn fit_view(&mut self) {
        self.change_view(ViewTransform::set_fit);
    }

    pub fn one_to_one(&mut self, scale_factor: f64) {
        self.change_view(|view| view.set_one_to_one(scale_factor));
    }

    /// Returns whether this zoom snapped to the fit stop.
    pub fn zoom_at(&mut self, position: winit::dpi::PhysicalPosition<f64>, factor: f64) -> bool {
        self.change_view(|view| view.zoom_at(position, factor))
            .unwrap_or(false)
    }

    pub fn pan_by(&mut self, delta_x: f64, delta_y: f64) {
        self.change_view(|view| view.pan_by(delta_x, delta_y));
    }

    pub fn exposure_stops(&self) -> f32 {
        self.rendering_options.exposure_stops
    }

    pub fn adjust_exposure(&mut self, delta_stops: f32) {
        self.set_exposure(self.rendering_options.exposure_stops + delta_stops);
    }

    pub fn set_exposure(&mut self, stops: f32) {
        let stops = if stops.is_finite() {
            stops.clamp(-MAX_EXPOSURE_STOPS, MAX_EXPOSURE_STOPS)
        } else {
            0.0
        };
        if stops.to_bits() == self.rendering_options.exposure_stops.to_bits() {
            return;
        }
        self.rendering_options.exposure_stops = stops;
        self.update_params();
        self.window.request_redraw();
    }

    pub fn reset_view_and_exposure(&mut self) {
        self.rendering_options.exposure_stops = 0.0;
        self.change_view(ViewTransform::set_fit);
    }

    /// Applies `change` to the loaded image's view, then schedules the work,
    /// uniforms, and frame that every view change needs.
    fn change_view<T>(&mut self, change: impl FnOnce(&mut ViewTransform) -> T) -> Option<T> {
        let result = self
            .image
            .loaded_mut()
            .map(|image| change(&mut image.view_transform));
        self.request_view_work();
        self.update_params();
        self.window.request_redraw();
        result
    }

    pub fn background(&self) -> BackgroundMode {
        self.rendering_options.background
    }

    pub fn cycle_background(&mut self) {
        self.set_background(next_background(self.rendering_options.background));
    }

    pub fn set_background(&mut self, background: BackgroundMode) {
        if background == self.rendering_options.background {
            return;
        }
        self.rendering_options.background = background;
        self.update_params();
        self.window.request_redraw();
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn wayland_monitor_changed(&self) -> bool {
        self.monitor_name != current_monitor_name(self.window.as_ref())
    }

    pub fn process_background_work(&mut self) -> Result<(), io::Error> {
        let Some(image) = self.image.loaded_mut() else {
            return Ok(());
        };
        let mut visual_change = image.bindings.tile_cache.process_completions(&self.queue)?;
        let resampled_view_changed = image
            .bindings
            .viewport_resampler
            .process_completions(&self.device);
        if resampled_view_changed {
            self.rebuild_image_bind_group();
            debug_assert!(self.image_gpu_budget_bytes() <= self.gpu_memory_limit_bytes);
            self.update_params();
            visual_change = true;
        }
        if visual_change {
            self.window.request_redraw();
        }
        Ok(())
    }

    fn request_view_work(&mut self) {
        if self.image.loaded().is_none() {
            return;
        }
        let resampling_gpu_bytes = self.current_resampling_reservation_bytes();
        if let Some(image) = self.image.loaded_mut() {
            image
                .bindings
                .viewport_resampler
                .set_memory_limit_bytes(resampling_gpu_bytes);
        }
        let resampling_binding_changed = self.request_resampling();
        let tile_binding_changed = self.rebudget_tile_cache(resampling_gpu_bytes);
        if let Some(image) = self.image.loaded_mut() {
            image
                .bindings
                .tile_cache
                .request_view(&self.queue, image.view_transform);
        }
        if resampling_binding_changed || tile_binding_changed {
            self.rebuild_image_bind_group();
        }
    }

    fn request_resampling(&mut self) -> bool {
        let Some(image) = self.image.loaded_mut() else {
            return false;
        };
        image.bindings.viewport_resampler.request_view(
            &self.device,
            (self.config.width, self.config.height),
            Some(image.view_transform),
            self.device.limits().max_texture_dimension_2d,
        )
    }

    fn current_resampling_reservation_bytes(&mut self) -> u64 {
        let Some(image) = self.image.loaded() else {
            return 0;
        };
        let view_transform = image.view_transform;
        let available_gpu_bytes = self
            .gpu_memory_limit_bytes
            .saturating_sub(image.coarse_gpu_bytes);
        self.resampling_reservation_bytes_with_warning(
            (self.config.width, self.config.height),
            Some(view_transform),
            self.device.limits().max_texture_dimension_2d,
            available_gpu_bytes,
        )
    }

    fn resampling_reservation_bytes_with_warning(
        &mut self,
        viewport_dimensions: (u32, u32),
        view_transform: Option<ViewTransform>,
        maximum_texture_dimension: u32,
        available_gpu_bytes: u64,
    ) -> u64 {
        let reservation = resampling_reservation(
            viewport_dimensions,
            view_transform,
            maximum_texture_dimension,
            available_gpu_bytes,
        );
        self.note_resampling_reservation(viewport_dimensions, reservation);
        reservation.bytes()
    }

    fn note_resampling_reservation(
        &mut self,
        viewport_dimensions: (u32, u32),
        reservation: ResamplingReservation,
    ) {
        match reservation {
            ResamplingReservation::Insufficient {
                required,
                available,
            } => {
                let Some(image) = self.image.loaded_mut() else {
                    return;
                };
                if !image.resampling_memory_shortfall_warned {
                    tracing::warn!(
                        viewport_width = viewport_dimensions.0,
                        viewport_height = viewport_dimensions.1,
                        required_mib = bytes_to_mib(required),
                        available_mib = bytes_to_mib(available),
                        gpu_memory_limit_mib = bytes_to_mib(self.gpu_memory_limit_bytes),
                        "GPU memory budget cannot hold the resampled viewport. Using image tiles or the coarse preview"
                    );
                    image.resampling_memory_shortfall_warned = true;
                }
            }
            ResamplingReservation::NotRequired | ResamplingReservation::Reserved(_) => {
                if let Some(image) = self.image.loaded_mut() {
                    image.resampling_memory_shortfall_warned = false;
                }
            }
        }
    }

    fn rebudget_tile_cache(&mut self, resampling_gpu_bytes: u64) -> bool {
        let Some(image) = self.image.loaded_mut() else {
            return false;
        };
        let tile_gpu_bytes = self
            .gpu_memory_limit_bytes
            .saturating_sub(image.coarse_gpu_bytes)
            .saturating_sub(resampling_gpu_bytes);
        let logical_tiles = image
            .store
            .tile_columns()
            .saturating_mul(image.store.tile_rows());
        let desired_capacity = working_set_capacity(
            logical_tiles,
            (self.config.width, self.config.height),
            tile_gpu_bytes,
            self.device.limits().max_texture_array_layers,
        );
        if desired_capacity == image.bindings.tile_cache.capacity() {
            return false;
        }
        let tile_cache = match TileCache::active(
            &self.workers,
            Arc::clone(&image.store),
            tile_gpu_bytes,
            (self.config.width, self.config.height),
        ) {
            Ok(cache) => cache,
            Err(error) => {
                tracing::warn!(%error, "failed to resize the GPU tile cache. Using the coarse preview");
                TileCache::fallback(&self.device)
            }
        };
        image.bindings.tile_cache = tile_cache;
        image.base_gpu_budget_bytes = image
            .coarse_gpu_bytes
            .saturating_add(image.bindings.tile_cache.gpu_bytes());
        debug_assert!(image.gpu_budget_bytes() <= self.gpu_memory_limit_bytes);
        true
    }

    fn rebuild_image_bind_group(&mut self) {
        let bindings = self
            .image
            .bindings()
            .presentation(self.egui_layer.texture(), &self.image_sampler);
        self.presentation
            .rebuild_bind_group(&self.device, &bindings);
    }

    pub fn render(&mut self) -> Result<RenderOutcome, GpuOperationError> {
        let display_refresh = if DisplayTargetProvider::QUERY_BEFORE_RENDER {
            self.refresh_surface_selection(
                "display target queried before render",
                SurfaceCapabilities::Unchanged,
            )?
        } else {
            DisplayRefresh::default()
        };
        let (surface_texture, suboptimal) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture) => (texture, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(texture) => (texture, true),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(RenderOutcome {
                    display_refresh,
                    presented: false,
                });
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.reconfigure("surface became outdated")?;
                self.window.request_redraw();
                return Ok(RenderOutcome {
                    display_refresh,
                    presented: false,
                });
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.recreate_surface()?;
                self.window.request_redraw();
                return Ok(RenderOutcome {
                    display_refresh,
                    presented: false,
                });
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(GpuOperationError::SurfaceValidation);
            }
        };
        let view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("presentation encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("presentation render pass"),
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
            pass.set_pipeline(&self.presentation.pipeline);
            pass.set_bind_group(0, &self.presentation.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        let command_buffer = encoder.finish();
        {
            // Keep presentation submission from splitting a worker's tile
            // upload and mip-generation submission into separate transactions.
            let _submission_guard = lock_unpoisoned(&self.workers.submission_lock);
            self.queue.submit([command_buffer]);
            self.window.pre_present_notify();
            self.queue.present(surface_texture);
        }

        if suboptimal {
            self.reconfigure("surface became suboptimal")?;
            self.window.request_redraw();
        }

        Ok(RenderOutcome {
            display_refresh,
            presented: true,
        })
    }

    #[cfg_attr(not(target_os = "linux"), expect(clippy::unnecessary_wraps))] // Only Wayland can lack an output before the first commit.
    pub fn startup_diagnostics_report(&self) -> Option<String> {
        // Windows and macOS expose their native HDR data through wgpu. Wayland
        // is queried by our separate color-management provider, so using wgpu's
        // empty DisplayHdrInfo there would hide the data that drove selection.
        #[cfg(target_os = "linux")]
        let raw_display_information = {
            // A Wayland window receives its output association only after the
            // first surface commit. Before then the report would describe a
            // potentially unrelated output.
            let monitor_name = self.monitor_name.as_deref()?;
            self.display_target_provider
                .raw_display_information(Some(monitor_name))
        };
        #[cfg(not(target_os = "linux"))]
        let raw_display_information =
            format!("{:#?}", self.surface.display_hdr_info(&self.adapter));
        Some(diagnostics::startup_report(
            &self.adapter,
            &self.surface,
            self.output_mode,
            self.selection,
            self.hdr_metadata_status,
            &raw_display_information,
            self.diagnostics_pattern,
        ))
    }

    pub fn image_diagnostics_report(&self) -> String {
        let loaded = self.image.loaded();
        diagnostics::image_report(ImageDiagnostics {
            background: self.rendering_options.background.as_str(),
            exposure_stops: self.rendering_options.exposure_stops,
            cpu_storage_bytes: loaded.map_or(0, |image| image.cpu_storage_bytes),
            upload_staging_buffer_bytes: loaded
                .map_or(FALLBACK_UPLOAD_STAGING_BUFFER_BYTES, |image| {
                    image.upload_staging_buffer_bytes
                }),
            allocator_report: self.device.generate_allocator_report(),
            coarse_mip_levels: loaded.map_or(1, |image| image.coarse_mip_levels),
            work: self.image_work_diagnostics(),
        })
    }

    pub fn image_finished_diagnostics_report(&self) -> String {
        diagnostics::image_finished_report(&self.image_work_diagnostics())
    }

    fn image_work_diagnostics(&self) -> ImageWorkDiagnostics {
        let bindings = self.image.bindings();
        ImageWorkDiagnostics {
            tile_cache: bindings.tile_cache.status(),
            tile_hits: bindings.tile_cache.hits(),
            tile_misses: bindings.tile_cache.misses(),
            viewport_resampler: bindings.viewport_resampler.status(),
            resampling_scratch_peak_bytes: bindings.viewport_resampler.scratch_peak_bytes(),
            gpu_image_budget_bytes: self.image_gpu_budget_bytes(),
            gpu_memory_limit_bytes: self.gpu_memory_limit_bytes,
        }
    }

    fn recreate_surface(&mut self) -> Result<(), GpuOperationError> {
        let surface = self.instance.create_surface(Arc::clone(&self.window))?;
        self.surface.replace(surface);
        self.reconfigure("surface was lost and recreated")
    }

    fn query_display_target(&self) -> HdrTarget {
        #[cfg(target_os = "linux")]
        {
            self.display_target_provider
                .target(self.monitor_name.as_deref())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let hdr_info = self.surface.display_hdr_info(&self.adapter);
            self.display_target_provider.target(&hdr_info)
        }
    }

    #[cfg_attr(not(target_os = "linux"), expect(clippy::unused_self))] // Only Wayland tracks the window's output name.
    fn refresh_monitor_name(&mut self) -> bool {
        #[cfg(target_os = "linux")]
        {
            let monitor_name = current_monitor_name(self.window.as_ref());
            let changed = monitor_name != self.monitor_name;
            self.monitor_name = monitor_name;
            changed
        }
        #[cfg(not(target_os = "linux"))]
        false
    }

    fn select_surface_for_target(
        &self,
        display_target: HdrTarget,
    ) -> Result<SurfaceSelection, SurfaceOutputError> {
        let capabilities = self.surface.get_capabilities(&self.adapter);
        select_surface_with_wayland_bootstrap(
            &capabilities.format_capabilities,
            self.output_mode,
            display_target,
            #[cfg(target_os = "linux")]
            self.monitor_name.as_deref(),
        )
    }

    fn select_surface(&self) -> Result<SurfaceSelection, SurfaceOutputError> {
        self.select_surface_for_target(self.query_display_target())
    }

    fn log_display_target_change(&self, display_target: HdrTarget, reason: &str) {
        let previous_display_target = self.selection.display_target();
        if display_target != previous_display_target {
            tracing::debug!(
                reason,
                ?previous_display_target,
                ?display_target,
                "display target changed"
            );
        }
    }

    fn set_selection(&mut self, selection: SurfaceSelection, reason: &str) {
        self.log_display_target_change(selection.display_target(), reason);
        self.selection = selection;
    }

    fn configure_surface(&mut self, selection: SurfaceSelection, reason: &str) {
        let candidate = selection.candidate();
        let previous_candidate = self.selection.candidate();
        let candidate_changed = candidate != previous_candidate;
        if candidate_changed {
            tracing::info!(
                reason,
                previous_format = ?previous_candidate.format,
                previous_color_space = ?previous_candidate.color_space,
                format = ?candidate.format,
                color_space = ?candidate.color_space,
                "surface output changed"
            );
        }

        let current_size = self.window.surface_size();
        if current_size.width > 0 && current_size.height > 0 {
            self.config.width = current_size.width;
            self.config.height = current_size.height;
        }
        self.config = surface_configuration(
            candidate,
            PhysicalSize::new(self.config.width, self.config.height),
        );
        let format_changed = candidate.format != previous_candidate.format;
        self.set_selection(selection, reason);
        if format_changed {
            let bindings = self
                .image
                .bindings()
                .presentation(self.egui_layer.texture(), &self.image_sampler);
            self.presentation
                .rebuild_pipeline(&self.device, candidate.format, &bindings);
        }
        {
            let submission_lock = Arc::clone(&self.workers.submission_lock);
            let _submission_guard = lock_unpoisoned(&submission_lock);
            let metadata = output_hdr_metadata(self.selection);
            let status = self.surface.configure(&self.config, metadata);
            self.set_hdr_metadata_status(status, reason);
        }
        self.update_params();
    }

    fn reconfigure(&mut self, reason: &str) -> Result<(), GpuOperationError> {
        self.refresh_monitor_name();
        let selection = self.select_surface()?;
        self.configure_surface(selection, reason);
        Ok(())
    }

    pub fn refresh_surface_selection(
        &mut self,
        reason: &str,
        capabilities: SurfaceCapabilities,
    ) -> Result<DisplayRefresh, GpuOperationError> {
        let monitor_changed = self.refresh_monitor_name();
        let display_target = self.query_display_target();
        let target_changed = display_target != self.selection.display_target();
        if !target_changed && capabilities == SurfaceCapabilities::Unchanged && !monitor_changed {
            return Ok(DisplayRefresh::default());
        }
        let eligibility_changed = display_target.is_ok() != self.selection.display_target().is_ok();
        let selection = if capabilities == SurfaceCapabilities::MayHaveChanged
            || monitor_changed
            || (self.output_mode == OutputMode::Auto && eligibility_changed)
        {
            self.select_surface_for_target(display_target)
        } else {
            self.selection.with_display_target(display_target)
        };
        let selection = match selection {
            Ok(selection) => selection,
            Err(error) => {
                self.log_display_target_change(display_target, reason);
                return Err(error.into());
            }
        };
        Ok(DisplayRefresh {
            render_changed: self.apply_surface_selection(selection, reason),
            target_changed,
        })
    }

    /// Returns whether the rendered output changed. Uniforms are already
    /// updated whenever this returns `true`.
    fn apply_surface_selection(&mut self, selection: SurfaceSelection, reason: &str) -> bool {
        if selection.requires_surface_reconfiguration(self.selection) {
            self.configure_surface(selection, reason);
            return true;
        }
        let previous = self.selection.output_luminance();
        let current = selection.output_luminance();
        self.set_selection(selection, reason);
        // The values are validated as finite and positive, so equality is exact.
        if current == previous {
            return false;
        }
        // HDR metadata describes only the peak. A new white, such as from the
        // Windows brightness slider, needs only new uniforms. Bits are compared
        // because pedantic Clippy rejects comparing floats directly.
        if current.peak_nits.to_bits() != previous.peak_nits.to_bits()
            && is_hdr_color_space(selection.candidate().color_space)
        {
            self.refresh_hdr_metadata(reason);
        }
        self.update_params();
        true
    }

    fn set_hdr_metadata_status(&mut self, status: SignalStatus, reason: &str) {
        if status != self.hdr_metadata_status {
            tracing::info!(
                reason,
                previous_status = %self.hdr_metadata_status,
                %status,
                "HDR metadata state changed"
            );
        }
        self.hdr_metadata_status = status;
    }

    fn refresh_hdr_metadata(&mut self, reason: &str) {
        let status = self
            .surface
            .set_metadata(output_hdr_metadata(self.selection));
        self.set_hdr_metadata_status(status, reason);
    }

    fn update_params(&self) {
        let image_dimensions = self.image.loaded().map(|image| image.dimensions);
        let view_transform = self.image.loaded().map(|image| image.view_transform);
        let bindings = self.image.bindings();
        let mut params = shader_parameters(
            self.selection,
            self.rendering_options,
            image_dimensions,
            self.source_peak_nits(),
            (self.config.width, self.config.height),
            view_transform,
            self.diagnostics_pattern,
        );
        params.tiled_image = bindings.tile_cache.should_sample(view_transform);
        params.tile_columns = bindings.tile_cache.tile_columns();
        params.resampled_viewport = bindings.viewport_resampler.is_active();
        let params = params.to_ne_bytes();
        self.queue
            .write_buffer(&self.presentation.params_buffer, 0, params.as_flattened());
    }
}

fn create_image_state(
    workers: &WorkerContext,
    viewport_dimensions: (u32, u32),
    gpu_memory_limit_bytes: u64,
    image: &DecodedImage,
    view_transform: ViewTransform,
) -> Result<(ImageState, ResamplingReservation), io::Error> {
    let WorkerContext { device, queue, .. } = workers;
    let store = &image.store;
    let (coarse_width, coarse_height) = store.coarse_dimensions();
    let coarse_gpu_bytes = rgba16f_texture_budget_bytes(
        coarse_width,
        coarse_height,
        mip_level_count(coarse_width, coarse_height),
        1,
    );
    if coarse_gpu_bytes > gpu_memory_limit_bytes {
        return Err(io::Error::other(format!(
            "the {} MiB GPU memory budget cannot hold the {:.2} MiB coarse image preview",
            gpu_memory_limit_bytes / BYTES_PER_MIB,
            bytes_to_mib(coarse_gpu_bytes),
        )));
    }
    let coarse_texture = create_coarse_texture(
        device,
        queue,
        store.coarse_pixels(),
        coarse_width,
        coarse_height,
    )?;
    let resampling_reservation = resampling_reservation(
        viewport_dimensions,
        Some(view_transform),
        device.limits().max_texture_dimension_2d,
        gpu_memory_limit_bytes.saturating_sub(coarse_gpu_bytes),
    );
    let resampling_gpu_bytes = resampling_reservation.bytes();
    let tile_gpu_bytes = gpu_memory_limit_bytes
        .saturating_sub(coarse_gpu_bytes)
        .saturating_sub(resampling_gpu_bytes);
    let tile_cache = TileCache::active(
        workers,
        Arc::clone(store),
        tile_gpu_bytes,
        viewport_dimensions,
    )?;
    let viewport_resampler =
        ViewportResampler::active(workers, Arc::clone(store), resampling_gpu_bytes);
    #[expect(clippy::cast_possible_truncation)] // Validated source peaks originate as f32.
    let source_peak_nits = image.source_peak.nits() as f32;
    let base_gpu_budget_bytes = coarse_gpu_bytes.saturating_add(tile_cache.gpu_bytes());
    let tile_extent = tile_texture_extent();
    let upload_staging_buffer_bytes = upload_staging_buffer_bytes(coarse_width, coarse_height)
        .max(upload_staging_buffer_bytes(tile_extent, tile_extent));
    Ok((
        ImageState {
            bindings: ImageBindings {
                coarse_texture,
                tile_cache,
                viewport_resampler,
            },
            store: Arc::clone(store),
            dimensions: (image.width, image.height),
            view_transform,
            source_peak_nits,
            base_gpu_budget_bytes,
            coarse_gpu_bytes,
            resampling_memory_shortfall_warned: false,
            cpu_storage_bytes: image.memory_cost_bytes,
            upload_staging_buffer_bytes,
            coarse_mip_levels: mip_level_count(coarse_width, coarse_height),
        },
        resampling_reservation,
    ))
}

fn resampling_reservation(
    viewport_dimensions: (u32, u32),
    view_transform: Option<ViewTransform>,
    maximum_texture_dimension: u32,
    available_gpu_bytes: u64,
) -> ResamplingReservation {
    let Some(required) = view_transform.and_then(|view| {
        required_resampling_gpu_bytes(viewport_dimensions, view.scale(), maximum_texture_dimension)
    }) else {
        return ResamplingReservation::NotRequired;
    };
    if required <= available_gpu_bytes {
        ResamplingReservation::Reserved(required)
    } else {
        ResamplingReservation::Insufficient {
            required,
            available: available_gpu_bytes,
        }
    }
}

/// Describes the output for the sidebar. HDR output is always PQ, so the
/// detail leaves it out. SDR output says why HDR is off.
fn output_status(
    selection: SurfaceSelection,
    output_mode: OutputMode,
    metadata_failed: bool,
) -> OutputStatus {
    if is_hdr_color_space(selection.candidate().color_space) {
        return OutputStatus {
            hdr: true,
            detail: format!(
                "{:.0} nits peak",
                selection.output_luminance().display_peak_nits
            ),
            problem: metadata_failed.then(|| {
                "HDR metadata could not be sent, so the image may look too dark".to_owned()
            }),
        };
    }
    let detail = match (output_mode, selection.display_target()) {
        (OutputMode::Sdr, _) => "Chosen with --output sdr".to_owned(),
        (_, Err(reason)) => {
            // The reason continues a sentence elsewhere. Here it starts one.
            let reason = reason.to_string();
            reason[..1].to_uppercase() + &reason[1..]
        }
        // Auto mode found HDR headroom, but the GPU surface has no PQ format.
        (_, Ok(_)) => "GPU has no HDR output format".to_owned(),
    };
    OutputStatus {
        hdr: false,
        detail,
        problem: None,
    }
}

#[expect(clippy::cast_possible_truncation)] // GPU uniforms intentionally keep explicit f32 coordinates.
fn shader_parameters(
    selection: SurfaceSelection,
    rendering_options: RenderingOptions,
    image_dimensions: Option<(u32, u32)>,
    source_peak_nits: f32,
    viewport_dimensions: (u32, u32),
    view_transform: Option<ViewTransform>,
    diagnostics_pattern: bool,
) -> PresentationParams {
    let candidate = selection.candidate();
    let (image_width, image_height) = image_dimensions.unwrap_or((1, 1));
    let center = view_transform.map_or((0.5, 0.5), |view| {
        (view.center().x as f32, view.center().y as f32)
    });
    let view_scale = view_transform.map_or(1.0, |view| view.scale() as f32);
    let OutputLuminance {
        peak_nits: output_peak_nits,
        white_nits,
        ..
    } = selection.output_luminance();
    // The source peak is relative to the working space's reference white. The
    // output shows that white at white_nits, so the peak scales with it to
    // describe the pixels the tone mapper sees. At 203 nits the factor is
    // exactly 1.
    let white_scale = white_nits / HDR_REFERENCE_WHITE_NITS;
    let exposure = rendering_options.exposure_stops.exp2();
    let effective_source_peak_nits = white_nits.max(source_peak_nits * white_scale * exposure);
    PresentationParams {
        pq_output: is_hdr_color_space(candidate.color_space),
        content_mode: if image_dimensions.is_some() {
            ContentMode::DecodedImage
        } else if diagnostics_pattern {
            ContentMode::DiagnosticsPattern
        } else {
            ContentMode::EmptyState
        },
        background_mode: background_shader_mode(rendering_options.background),
        presentation_white_nits: white_nits,
        effective_source_peak_nits,
        output_peak_nits,
        exposure_scale: exposure,
        effective_source_peak_pq: pq_oetf(effective_source_peak_nits / PQ_PEAK_NITS),
        output_peak_pq: pq_oetf(output_peak_nits / PQ_PEAK_NITS),
        viewport_width: viewport_dimensions.0,
        viewport_height: viewport_dimensions.1,
        image_width,
        image_height,
        view_center_x: center.0,
        view_center_y: center.1,
        view_scale,
        tiled_image: false,
        tile_size: TILE_SIZE,
        tile_columns: 0,
        tile_gutter: TILE_GUTTER,
        resampled_viewport: false,
    }
}

fn background_shader_mode(background: BackgroundMode) -> u32 {
    match background {
        BackgroundMode::Black => 0,
        BackgroundMode::Checkerboard => 1,
        BackgroundMode::White => 2,
        BackgroundMode::MiddleGray => 3,
    }
}

fn next_background(background: BackgroundMode) -> BackgroundMode {
    match background {
        BackgroundMode::Black => BackgroundMode::MiddleGray,
        BackgroundMode::MiddleGray => BackgroundMode::White,
        BackgroundMode::White => BackgroundMode::Checkerboard,
        BackgroundMode::Checkerboard => BackgroundMode::Black,
    }
}

#[cfg(test)]
mod tests;
