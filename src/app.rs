//! [`Application`] owns the open windows and passes events on to them. Each
//! [`Viewer`] is one window and coordinates its input, file transfers, events,
//! and GPU lifecycle. Image selection and decode/cache/prefetch state live in
//! [`session::ImageSession`].

#[cfg(target_os = "linux")]
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use winit::application::ApplicationHandler;
use winit::cursor::CursorIcon;
use winit::data_transfer::{DataTransferId, TypeHint, TypedData};
use winit::dpi::{LogicalPosition, LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{
    ButtonSource, ElementState, KeyEvent, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent,
};
use winit::event_loop::{
    ActiveEventLoop, AsyncRequestSerial, ControlFlow, DndAction, EventLoop, EventLoopProxy,
};
use winit::keyboard::ModifiersState;
use winit::monitor::Fullscreen;
#[cfg(target_os = "macos")]
use winit::platform::macos::ActiveEventLoopExtMacOS;
#[cfg(target_os = "linux")]
use winit::platform::{
    startup_notify::{self, EventLoopExtStartupNotify},
    wayland::{EventLoopBuilderExtWayland, WindowAttributesWayland},
};
use winit::window::{Window, WindowAttributes, WindowId};

#[cfg(target_os = "linux")]
use crate::APPLICATION_ID;
use crate::APPLICATION_NAME;
use crate::app_icon;
#[cfg(target_os = "linux")]
use crate::cli::OutputMode;
use crate::cli::{Cli, ToolbarMode};
use crate::diagnostics;
use crate::error::{AppError, RuntimeError};
use crate::gpu;
use crate::ui::view::{Action, ImageView, OutputStatusLine, Screen};
use crate::ui::{Notice, UiRuntime};
use xl_view::color::HDR_REFERENCE_WHITE_NITS;
use xl_view::decode::{DecodeCompletion, DecodeCoordinator, DecodeLimits, ImageKey};
use xl_view::memory::total_system_memory_bytes;
use xl_view::units::{BYTES_PER_MIB, mib_to_bytes, milliseconds, u64_from_usize};

mod decoded_cache;
mod files;
mod folder;
mod info;
mod input;
mod session;

use self::decoded_cache::automatic_decoded_cache_bytes;
use self::files::{
    FilePickerResult, absolute_path, dropped_file_paths, first_image_path, open_failure,
    select_image_file,
};
use self::folder::{FolderDirection, FolderPosition, FolderReadError, NeighborPaths};
use self::input::{
    FullscreenState, KeyboardAction, PrimaryClickTracker, image_cursor, keyboard_action,
};
use self::session::{DecodeEffect, ImageSession, NavigationEffect, PendingImageInstall};

const FULLSCREEN_CURSOR_HIDE_DELAY: Duration = Duration::from_secs(2);
const HDR_SHOWN_IN_SDR: &str = "HDR image shown in standard range";
#[cfg(target_os = "linux")]
const WAYLAND_MONITOR_POLL_INTERVAL: Duration = Duration::from_millis(500);
const INITIAL_WINDOW_SIZE: LogicalSize<f64> = LogicalSize::new(1024.0, 682.0);
/// How far a new window is placed from the one before, in logical pixels.
const WINDOW_CASCADE_OFFSET: f64 = 28.0;
/// Finder can open this many files at once. More would flood the screen and
/// memory.
#[cfg(target_os = "macos")]
const MAX_FILES_PER_OPEN: usize = 10;
const NEW_WINDOW_FAILURE: &str = "Failed to create a new window";
const KEYBOARD_ZOOM_IN_FACTOR: f64 = 1.25;
const KEYBOARD_ZOOM_OUT_FACTOR: f64 = 0.8;
const KEYBOARD_PAN_STEP_PIXELS: f64 = 64.0;
const EXPOSURE_STEP_STOPS: f32 = 0.25;
// Each wheel line multiplies the zoom by exp(0.18), about 1.2.
const WHEEL_LOG_ZOOM_PER_LINE: f64 = 0.18;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PinchDirection {
    In,
    Out,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StartupDiagnosticsState {
    Pending,
    Finished,
}

/// What a viewer cannot do itself and asks [`Application`] for.
#[derive(Debug)]
enum WindowRequest {
    New,
    Close,
    /// The window cannot recover from this error.
    Fail(RuntimeError),
}

/// One window with its own image, view, GPU state and UI.
struct Viewer {
    /// The cursor last set on the window.
    applied_cursor: Option<CursorIcon>,
    cursor_hide_deadline: Option<Instant>,
    cursor_position: Option<PhysicalPosition<f64>>,
    cursor_visibility: CursorVisibility,
    display_change_pending: Arc<AtomicBool>,
    startup_diagnostics: StartupDiagnosticsState,
    event_receiver: Receiver<UserEvent>,
    event_sender: UserEventSender,
    file_picker_state: FilePickerState,
    /// The shown image's place in its folder, for the toolbar.
    folder_position: Option<FolderPosition>,
    /// The place of the image that folder navigation opens. It becomes
    /// `folder_position` when that image is shown, without another lookup.
    navigation_position: Option<FolderPosition>,
    fullscreen: FullscreenState,
    gpu: Option<gpu::GpuState>,
    gpu_options: gpu::GpuOptions,
    info_visible: bool,
    is_dragging: bool,
    last_drag_position: Option<PhysicalPosition<f64>>,
    modifiers: ModifiersState,
    pending_drop: Option<PendingDrop>,
    pinch_fit_block: Option<PinchDirection>,
    primary_click: PrimaryClickTracker,
    session: ImageSession,
    title_hdr_surface: Option<bool>,
    toolbar: ToolbarMode,
    /// Exists together with the window.
    ui: Option<UiRuntime>,
    /// egui's cursor while the pointer is over the UI.
    ui_cursor: Option<CursorIcon>,
    window: Option<Arc<dyn Window>>,
    window_request: Option<WindowRequest>,
}

#[derive(Clone)]
struct UserEventSender {
    sender: Sender<UserEvent>,
    proxy: EventLoopProxy,
}

impl UserEventSender {
    /// Does nothing once the viewer is closed, as nobody needs the result then.
    fn send(&self, event: UserEvent) {
        if self.sender.send(event).is_ok() {
            self.proxy.wake_up();
        }
    }
}

#[derive(Debug)]
struct PendingDrop {
    id: DataTransferId,
    fetch_serial: AsyncRequestSerial,
    dropped: bool,
    /// `None` until the paths have arrived.
    data: Option<PendingDropData>,
}

#[derive(Debug)]
enum PendingDropData {
    Path(PathBuf),
    Unsupported,
    /// The dropped paths could not be read, so it is unknown what they are.
    Unreadable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FilePickerState {
    Closed,
    Open,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CursorVisibility {
    Hidden,
    Visible,
}

impl PendingDrop {
    fn take_ready_data(&mut self) -> Option<PendingDropData> {
        if self.dropped { self.data.take() } else { None }
    }
}

impl Viewer {
    fn new(
        cli: &Cli,
        decode_limits: DecodeLimits,
        decoded_cache_bytes: u64,
        proxy: EventLoopProxy,
    ) -> Result<Self, RuntimeError> {
        let (sender, event_receiver) = mpsc::channel();
        let event_sender = UserEventSender { sender, proxy };
        let decode_event_sender = event_sender.clone();
        let decode_coordinator = DecodeCoordinator::spawn(decode_limits, move |completion| {
            decode_event_sender.send(UserEvent::DecodeComplete(Box::new(completion)));
        })
        .map_err(RuntimeError::DecodeCoordinator)?;
        Ok(Self {
            applied_cursor: None,
            cursor_hide_deadline: None,
            cursor_position: None,
            cursor_visibility: CursorVisibility::Visible,
            display_change_pending: Arc::new(AtomicBool::new(false)),
            startup_diagnostics: if cli.diagnostics {
                StartupDiagnosticsState::Pending
            } else {
                StartupDiagnosticsState::Finished
            },
            event_receiver,
            event_sender,
            file_picker_state: FilePickerState::Closed,
            folder_position: None,
            navigation_position: None,
            fullscreen: FullscreenState::Windowed,
            gpu: None,
            gpu_options: gpu::GpuOptions {
                output_mode: cli.output,
                background: cli.background,
                diagnostics: cli.diagnostics,
                memory_limit_bytes: mib_to_bytes(cli.gpu_memory),
            },
            info_visible: false,
            is_dragging: false,
            last_drag_position: None,
            modifiers: ModifiersState::empty(),
            pending_drop: None,
            pinch_fit_block: None,
            primary_click: PrimaryClickTracker::default(),
            // No surface exists yet, so gain map images start as their SDR image
            // unless the output is forced to PQ.
            session: ImageSession::new(
                decoded_cache_bytes,
                decode_coordinator,
                gpu::gain_map_rendition(cli.output, false),
            ),
            title_hdr_surface: None,
            toolbar: cli.toolbar,
            ui: None,
            ui_cursor: None,
            window: None,
            window_request: None,
        })
    }

    /// Gives up on this window after an error it cannot recover from.
    fn fail(&mut self, error: RuntimeError) {
        self.set_window_request(WindowRequest::Fail(error));
    }

    /// Asks [`Application`] for `request`. A window that is about to close
    /// takes no other request.
    fn set_window_request(&mut self, request: WindowRequest) {
        if matches!(self.window_request, None | Some(WindowRequest::New)) {
            self.window_request = Some(request);
        }
    }

    fn select_path(&mut self, path: PathBuf, direction: Option<FolderDirection>) {
        if let Some(install) = self.session.select_path(path, direction) {
            self.install_image(install);
        } else {
            self.update_window_title();
            self.request_ui_pass();
        }
    }

    fn install_image(&mut self, install: PendingImageInstall) {
        let previous_image_report = self.current_image_finished_report("replaced");
        if let Some(gpu) = self.gpu.as_mut() {
            if let Err(error) = gpu.set_image(install.image(), install.preserves_view()) {
                tracing::warn!(
                    path = %install.path().display(),
                    purpose = "demand",
                    selection_generation = install.generation(),
                    direction = ?install.direction(),
                    %error,
                    "failed to install the decoded image on the GPU"
                );
                self.session.reject_install(&install);
                self.update_window_title();
                return;
            }
            if let Some(report) = previous_image_report {
                diagnostics::print_report("image-finished", &report);
            }
        }

        let retain_decoded_image = self.gpu.is_none();
        self.session.commit_install(install, retain_decoded_image);
        self.update_window_title();
        self.start_folder_position_lookup();
        self.request_ui_pass();
        self.update_cursor();
        self.request_redraw();
        self.sync_image_rendition();
    }

    /// Gain map images follow the output surface: their SDR image unless it
    /// is HDR. When the surface changes, the session decodes the shown image
    /// again and swaps it in.
    fn sync_image_rendition(&mut self) {
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        self.session.sync_rendition(gpu.gain_map_rendition());
    }

    fn start_neighbor_lookup(&mut self) {
        let Some(request) = self.session.begin_neighbor_lookup() else {
            return;
        };
        let generation = request.generation;
        let anchor_key = request.anchor_key.clone();
        let anchor_path = request.anchor_path.clone();
        let event_sender = self.event_sender.clone();
        let spawn = std::thread::Builder::new()
            .name("xl-view-neighbor-prefetch-lookup".to_owned())
            .spawn(move || {
                let result = folder::neighbors(&anchor_path);
                event_sender.send(UserEvent::NeighborPathsComplete {
                    generation,
                    anchor_key,
                    result,
                });
            });
        if let Err(error) = spawn {
            self.session.neighbor_lookup_start_failed(&request, &error);
        }
    }

    /// Finds the shown image's place in its folder for the toolbar. Showing
    /// another rendition of the same file keeps the one already found.
    fn start_folder_position_lookup(&mut self) {
        let Some(path) = self.session.current_path().map(Path::to_path_buf) else {
            return;
        };
        if self
            .folder_position
            .as_ref()
            .is_some_and(|position| position.path == path)
        {
            return;
        }
        // Taken by any shown image, so a place found for an image that was
        // never shown cannot be used much later.
        if let Some(position) = self
            .navigation_position
            .take()
            .filter(|position| position.path == path)
        {
            self.folder_position = Some(position);
            return;
        }
        let event_sender = self.event_sender.clone();
        let spawn = std::thread::Builder::new()
            .name("xl-view-folder-position".to_owned())
            .spawn(move || {
                let result = folder::position(&path);
                event_sender.send(UserEvent::FolderPositionComplete { path, result });
            });
        if let Err(error) = spawn {
            tracing::debug!(%error, "failed to start the folder position lookup");
        }
    }

    fn handle_folder_position(
        &mut self,
        path: &Path,
        result: Result<Option<FolderPosition>, FolderReadError>,
    ) {
        if self.session.current_path() != Some(path) {
            return;
        }
        self.folder_position = result.unwrap_or_else(|error| {
            tracing::debug!(%error, "failed to find the image's folder position");
            None
        });
        self.request_ui_pass();
    }

    /// The shown image's place in its folder, once it is known.
    fn current_folder_position(&self) -> Option<(usize, usize)> {
        let current = self.session.current_path()?;
        self.folder_position
            .as_ref()
            .filter(|position| position.path == current)
            .map(|position| (position.index, position.count))
    }

    fn navigate_folder(&mut self, direction: FolderDirection) {
        let Some(request) = self.session.begin_navigation(direction) else {
            self.update_window_title();
            return;
        };
        self.update_window_title();
        let generation = request.generation;
        let lookup_direction = request.direction;
        let lookup_path = request.source_path.clone();
        let event_sender = self.event_sender.clone();
        let spawn = std::thread::Builder::new()
            .name("xl-view-folder-navigation".to_owned())
            .spawn(move || {
                let result = folder::adjacent_image(&lookup_path, lookup_direction);
                event_sender.send(UserEvent::FolderNavigationComplete {
                    generation,
                    direction: lookup_direction,
                    source_path: lookup_path,
                    result,
                });
            });
        if let Err(error) = spawn {
            self.session.navigation_start_failed(&request, &error);
            self.update_window_title();
        }
    }

    fn open_file_picker(&mut self) {
        if self.file_picker_state == FilePickerState::Open {
            return;
        }
        let Some(window) = self.window.as_ref().map(Arc::clone) else {
            return;
        };
        let current_folder = self
            .session
            .current_path()
            .and_then(Path::parent)
            .map(Path::to_path_buf);
        let event_sender = self.event_sender.clone();
        let spawn = std::thread::Builder::new()
            .name("xl-view-file-picker".to_owned())
            .spawn(move || {
                let result = select_image_file(window.as_ref(), current_folder);
                event_sender.send(UserEvent::FilePickerComplete(result));
            });
        match spawn {
            Ok(_) => self.file_picker_state = FilePickerState::Open,
            Err(error) => {
                tracing::warn!(%error, "failed to start the file picker");
                // The error is about the thread, so only the log shows it.
                self.session.notify(Notice::error(
                    "Failed to open the file picker. Drop an image or open one from the command line",
                ));
            }
        }
    }

    fn handle_file_picker_result(&mut self, result: FilePickerResult) {
        self.file_picker_state = FilePickerState::Closed;
        match result {
            FilePickerResult::Selected(path) => self.select_path(path, None),
            FilePickerResult::Canceled => {}
            FilePickerResult::Unsupported(path) => {
                tracing::warn!(path = %path.display(), "selected file is not a supported image");
                self.session
                    .notify(Notice::error(open_failure(&path, "not a supported image")));
            }
        }
    }

    /// Over the UI, egui picks the cursor, such as a hand over a button. A
    /// drag of the image keeps the grabbing hand, even over the UI.
    fn update_cursor(&mut self) {
        let cursor = match self.ui_cursor {
            Some(cursor) if !self.is_dragging => cursor,
            _ => image_cursor(self.session.has_loaded_image(), self.is_dragging),
        };
        if self.applied_cursor == Some(cursor) {
            return;
        }
        if let Some(window) = self.window.as_ref() {
            window.set_cursor(cursor.into());
            self.applied_cursor = Some(cursor);
        }
    }

    fn set_cursor_visibility(&mut self, visible: bool) {
        let visibility = if visible {
            CursorVisibility::Visible
        } else {
            CursorVisibility::Hidden
        };
        if self.cursor_visibility == visibility {
            return;
        }
        self.cursor_visibility = visibility;
        if let Some(window) = self.window.as_ref() {
            window.set_cursor_visible(visible);
        }
    }

    fn note_pointer_activity(&mut self, now: Instant) {
        self.set_cursor_visibility(true);
        self.cursor_hide_deadline =
            fullscreen_cursor_hide_deadline(self.fullscreen, self.is_dragging, now);
    }

    fn show_cursor_without_timeout(&mut self) {
        self.cursor_hide_deadline = None;
        self.set_cursor_visibility(true);
    }

    fn hide_fullscreen_cursor_if_due(&mut self, now: Instant) {
        if self
            .cursor_hide_deadline
            .is_some_and(|deadline| now >= deadline)
        {
            self.cursor_hide_deadline = None;
            // Like the toolbar, the cursor stays while it rests on the UI.
            // This is judged now, after the UI has seen the latest input.
            if !self.ui.as_ref().is_some_and(UiRuntime::has_pointer) {
                self.set_cursor_visibility(false);
            }
        }
    }

    fn stop_dragging(&mut self) {
        self.is_dragging = false;
        self.last_drag_position = None;
        self.update_cursor();
    }

    fn toggle_fullscreen(&mut self) {
        self.set_fullscreen(self.fullscreen.toggled());
    }

    fn set_fullscreen(&mut self, fullscreen: FullscreenState) {
        self.fullscreen = fullscreen;
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.fit_view();
        }
        if let Some(window) = self.window.as_ref() {
            window.set_fullscreen(
                (fullscreen == FullscreenState::Fullscreen).then_some(Fullscreen::Borderless(None)),
            );
        }
        self.note_pointer_activity(Instant::now());
    }

    fn update_window_title(&mut self) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        let title = if let Some(message) = self.session.status_message() {
            format!("{APPLICATION_NAME} - {message}")
        } else if let Some(image) = self.session.loaded_image() {
            if image.hdr_source && self.gpu.as_ref().is_some_and(|gpu| !gpu.is_hdr_surface()) {
                format!(
                    "{APPLICATION_NAME} - {} - {}x{} - {HDR_SHOWN_IN_SDR}",
                    image.file_name, image.dimensions.0, image.dimensions.1
                )
            } else {
                format!(
                    "{APPLICATION_NAME} - {} - {}x{}",
                    image.file_name, image.dimensions.0, image.dimensions.1
                )
            }
        } else {
            format!("{APPLICATION_NAME} - No image open")
        };
        window.set_title(&title);
        self.title_hdr_surface = self.gpu.as_ref().map(gpu::GpuState::is_hdr_surface);
    }

    /// Runs wherever the output surface may have changed.
    fn sync_to_surface(&mut self) {
        if self.gpu.as_ref().map(gpu::GpuState::is_hdr_surface) != self.title_hdr_surface {
            self.update_window_title();
            self.request_ui_pass();
        }
        self.sync_image_rendition();
    }

    fn request_ui_pass(&mut self) {
        if let Some(ui) = self.ui.as_mut() {
            ui.request_pass();
        }
    }

    /// A display change can change the sidebar's status line.
    fn note_display_refresh(&mut self, refresh: gpu::DisplayRefresh) {
        if refresh.target_changed || refresh.render_changed {
            self.request_ui_pass();
        }
    }

    /// The sidebar floats over the image. The image keeps its fit.
    fn toggle_info(&mut self) {
        self.info_visible = !self.info_visible;
        self.request_ui_pass();
    }

    /// Runs UI passes that are due: after input, after something the UI
    /// shows changed, or when an animation asked for one. A pass draws only
    /// when it looks different, and its actions may ask for one more.
    /// Returns whether the window needs a redraw to show them.
    fn run_due_ui_passes(&mut self, now: Instant) -> bool {
        let mut changed = false;
        // An action such as opening the sidebar asks for one more pass to
        // show it. Two passes are enough, and a loop can never run forever.
        for _ in 0..2 {
            if !self.ui.as_ref().is_some_and(|ui| ui.is_due(now)) {
                break;
            }
            changed |= self.run_ui_pass();
        }
        changed
    }

    /// Runs one UI pass, draws it when it changed, and then applies what the
    /// user did in it. Returns whether the drawn UI changed.
    fn run_ui_pass(&mut self) -> bool {
        let (Some(gpu), Some(window)) = (self.gpu.as_ref(), self.window.as_ref()) else {
            return false;
        };
        let size = window.surface_size();
        let status = gpu.output_status();
        let (exposure_stops, background) = (gpu.exposure_stops(), gpu.background());
        let position = self.current_folder_position();
        // An HDR image on an SDR output is shown in standard range. That is
        // worth a warning, unlike an SDR image there.
        let tone_mapped = self
            .session
            .loaded_image()
            .is_some_and(|image| image.hdr_source && !status.hdr);
        let warnings: Vec<&str> = status
            .problem
            .as_deref()
            .into_iter()
            .chain(tone_mapped.then_some(HDR_SHOWN_IN_SDR))
            .collect();
        let screen = match self.session.loaded_image() {
            Some(image) => Screen::Image(ImageView {
                file_name: &image.file_name,
                position,
                info_visible: self.info_visible,
                sections: &image.sections,
                status: OutputStatusLine {
                    hdr_output: status.hdr,
                    detail: &status.detail,
                    warnings: &warnings,
                },
                exposure_stops,
                background,
                toolbar: self.toolbar,
            }),
            None if self.gpu_options.diagnostics => Screen::Blank,
            None => Screen::Welcome,
        };
        let progress = self.session.progress();
        let Some(ui) = self.ui.as_mut() else {
            return false;
        };
        let pass = ui.run(size, &screen, progress.as_ref());
        let changed = self
            .gpu
            .as_mut()
            .is_some_and(|gpu| gpu.render_ui(pass.frame, pass.panels, pass.blur_radius));
        self.ui_cursor = pass.cursor;
        self.update_cursor();
        for action in pass.actions {
            self.handle_ui_action(action);
        }
        changed
    }

    fn handle_ui_action(&mut self, action: Action) {
        match action {
            Action::Open => self.open_file_picker(),
            Action::Previous => self.navigate_folder(FolderDirection::Previous),
            Action::Next => self.navigate_folder(FolderDirection::Next),
            Action::SetExposure(stops) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.set_exposure(stops);
                }
            }
            Action::SetBackground(background) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.set_background(background);
                }
            }
            Action::ToggleInfo => self.toggle_info(),
            Action::ToggleToolbarPin => {
                self.toolbar = match self.toolbar {
                    ToolbarMode::Auto => ToolbarMode::Pinned,
                    ToolbarMode::Pinned => ToolbarMode::Auto,
                    // A click on the fading bar keeps it hidden.
                    ToolbarMode::Hidden => ToolbarMode::Hidden,
                };
            }
        }
        self.request_ui_pass();
    }

    fn begin_file_drop(&mut self, event_loop: &dyn ActiveEventLoop, id: DataTransferId) {
        self.pending_drop = None;

        let transfer = match event_loop.data_transfer(id) {
            Ok(transfer) => transfer,
            Err(error) => {
                tracing::warn!(%error, "failed to inspect dragged data");
                return;
            }
        };
        if !transfer.has_type(&TypeHint::UriList) {
            let _ = event_loop.set_valid_dnd_actions(id, &[]);
            return;
        }
        if let Err(error) = event_loop.set_valid_dnd_actions(id, &[DndAction::Copy]) {
            tracing::warn!(%error, "failed to accept dragged file paths");
            return;
        }

        match event_loop.fetch_data_transfer(id, &TypeHint::UriList) {
            Ok(fetch_serial) => {
                self.pending_drop = Some(PendingDrop {
                    id,
                    fetch_serial,
                    dropped: false,
                    data: None,
                });
            }
            Err(error) => {
                let _ = event_loop.set_valid_dnd_actions(id, &[]);
                tracing::warn!(%error, "failed to read dragged file paths");
            }
        }
    }

    fn finish_pending_drop_if_ready(&mut self) {
        let data = self
            .pending_drop
            .as_mut()
            .and_then(PendingDrop::take_ready_data);
        let Some(data) = data else {
            return;
        };
        self.pending_drop = None;
        match data {
            PendingDropData::Path(path) => self.select_path(path, None),
            PendingDropData::Unsupported => {
                self.session.notify(Notice::error(
                    "Failed to open the dropped files: no supported image",
                ));
            }
            PendingDropData::Unreadable => {
                self.session
                    .notify(Notice::error("Failed to read the dropped files"));
            }
        }
    }

    fn handle_decode_completion(&mut self, completion: DecodeCompletion) {
        match self.session.handle_decode_completion(completion) {
            DecodeEffect::Install(install) => self.install_image(install),
            DecodeEffect::StatusChanged => self.update_window_title(),
            DecodeEffect::None => {}
        }
    }

    fn handle_user_event(&mut self, event: UserEvent) {
        match event {
            UserEvent::DecodeComplete(completion) => self.handle_decode_completion(*completion),
            UserEvent::FilePickerComplete(result) => self.handle_file_picker_result(result),
            UserEvent::FolderNavigationComplete {
                generation,
                direction,
                source_path,
                result,
            } => match self.session.handle_navigation_result(
                generation,
                direction,
                &source_path,
                result,
            ) {
                NavigationEffect::Select {
                    position,
                    direction,
                } => {
                    let path = position.path.clone();
                    self.navigation_position = Some(position);
                    self.select_path(path, Some(direction));
                }
                NavigationEffect::StatusChanged => self.update_window_title(),
                NavigationEffect::None => {}
            },
            UserEvent::NeighborPathsComplete {
                generation,
                anchor_key,
                result,
            } => self
                .session
                .handle_neighbor_paths(generation, &anchor_key, result),
            UserEvent::GpuFailure(failure) => {
                self.fail(failure.into());
            }
            UserEvent::DisplayChanged => {
                self.display_change_pending.store(false, Ordering::Relaxed);
                self.refresh_display_state(
                    "display parameters changed",
                    gpu::SurfaceCapabilities::Unchanged,
                    RuntimeError::DisplayChange,
                );
            }
            UserEvent::FolderPositionComplete { path, result } => {
                self.handle_folder_position(&path, result);
            }
            UserEvent::GpuWorkReady => {
                if let Some(gpu) = self.gpu.as_mut()
                    && let Err(error) = gpu.process_background_work()
                {
                    self.fail(RuntimeError::GpuBackgroundWork(error));
                    return;
                }
                self.request_redraw();
            }
        }
    }

    fn request_redraw(&self) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }

    fn scale_factor(&self) -> f64 {
        self.window
            .as_ref()
            .map_or(1.0, |window| window.scale_factor())
    }

    fn zoom_anchor(&self) -> Option<PhysicalPosition<f64>> {
        self.cursor_position.or_else(|| {
            self.window.as_ref().map(|window| {
                let size = window.surface_size();
                PhysicalPosition::new(f64::from(size.width) / 2.0, f64::from(size.height) / 2.0)
            })
        })
    }

    fn handle_keyboard_action(&mut self, action: KeyboardAction) {
        let zoom_anchor = self.zoom_anchor();
        let scale_factor = self.scale_factor();
        match (action, self.gpu.as_mut()) {
            (KeyboardAction::NewWindow, _) => self.set_window_request(WindowRequest::New),
            (KeyboardAction::CloseWindow, _) => {
                self.set_window_request(WindowRequest::Close);
                return;
            }
            (KeyboardAction::Open, _) => self.open_file_picker(),
            (KeyboardAction::ToggleMetadata, _) => self.toggle_info(),
            (KeyboardAction::CycleToolbar, _) => {
                let (toolbar, message) = match self.toolbar {
                    ToolbarMode::Auto => (ToolbarMode::Pinned, "Toolbar pinned"),
                    ToolbarMode::Pinned => {
                        (ToolbarMode::Hidden, "Toolbar hidden. Press T to show it")
                    }
                    ToolbarMode::Hidden => (ToolbarMode::Auto, "Toolbar hides automatically"),
                };
                self.toolbar = toolbar;
                // A switch to auto shows nothing while the pointer rests.
                // The toast tells what changed.
                self.session.notify(Notice::info(message));
            }
            (KeyboardAction::ToggleFullscreen, _) => self.toggle_fullscreen(),
            (KeyboardAction::LeaveFullscreen, _) => self.set_fullscreen(FullscreenState::Windowed),
            (KeyboardAction::PreviousImage, _) => self.navigate_folder(FolderDirection::Previous),
            (KeyboardAction::NextImage, _) => self.navigate_folder(FolderDirection::Next),
            (KeyboardAction::Fit, Some(gpu)) => gpu.fit_view(),
            (KeyboardAction::OneToOne, Some(gpu)) => gpu.one_to_one(scale_factor),
            (KeyboardAction::ZoomIn, Some(gpu)) => {
                if let Some(position) = zoom_anchor {
                    gpu.zoom_at(position, KEYBOARD_ZOOM_IN_FACTOR);
                }
            }
            (KeyboardAction::ZoomOut, Some(gpu)) => {
                if let Some(position) = zoom_anchor {
                    gpu.zoom_at(position, KEYBOARD_ZOOM_OUT_FACTOR);
                }
            }
            (KeyboardAction::ExposureDown, Some(gpu)) => gpu.adjust_exposure(-EXPOSURE_STEP_STOPS),
            (KeyboardAction::ExposureUp, Some(gpu)) => gpu.adjust_exposure(EXPOSURE_STEP_STOPS),
            (KeyboardAction::ResetViewAndExposure, Some(gpu)) => gpu.reset_view_and_exposure(),
            (KeyboardAction::CycleBackground, Some(gpu)) => gpu.cycle_background(),
            (KeyboardAction::PanLeft, Some(gpu)) => gpu.pan_by(KEYBOARD_PAN_STEP_PIXELS, 0.0),
            (KeyboardAction::PanRight, Some(gpu)) => gpu.pan_by(-KEYBOARD_PAN_STEP_PIXELS, 0.0),
            (KeyboardAction::PanUp, Some(gpu)) => gpu.pan_by(0.0, KEYBOARD_PAN_STEP_PIXELS),
            (KeyboardAction::PanDown, Some(gpu)) => gpu.pan_by(0.0, -KEYBOARD_PAN_STEP_PIXELS),
            (_, None) => {}
        }
        self.update_window_title();
        // Exposure, background and the sidebar show the result.
        self.request_ui_pass();
    }

    fn handle_surface_resized(&mut self, size: PhysicalSize<u32>, scale_factor: f64) {
        if let Some(gpu) = self.gpu.as_mut()
            && let Err(error) = gpu.resize(size, scale_factor)
        {
            self.fail(RuntimeError::SurfaceResize(error));
            return;
        }
        self.sync_to_surface();
        self.request_ui_pass();
        self.request_redraw();
    }

    fn handle_scale_factor_changed(&mut self, scale_factor: f64) {
        if let Some(ui) = self.ui.as_mut() {
            ui.set_scale_factor(scale_factor);
        }
        if let Some(window) = self.window.as_ref() {
            let size = window.surface_size();
            self.handle_surface_resized(size, scale_factor);
        }
    }

    /// Returns `false` after a refresh failure has been recorded as fatal.
    fn refresh_display_state(
        &mut self,
        reason: &str,
        capabilities: gpu::SurfaceCapabilities,
        error_context: fn(gpu::GpuOperationError) -> RuntimeError,
    ) -> bool {
        let Some(gpu) = self.gpu.as_mut() else {
            return true;
        };
        let refresh = match gpu.refresh_surface_selection(reason, capabilities) {
            Ok(refresh) => refresh,
            Err(error) => {
                self.fail(error_context(error));
                return false;
            }
        };
        self.sync_to_surface();
        if refresh.render_changed {
            self.request_redraw();
        }
        self.note_display_refresh(refresh);
        true
    }

    fn handle_window_moved(&mut self) {
        if !self.refresh_display_state(
            "window moved to another output",
            gpu::SurfaceCapabilities::MayHaveChanged,
            RuntimeError::DisplayMove,
        ) {
            return;
        }
        // The startup report waits until Wayland has identified the window's
        // output and is printed by a redraw. When an idle window notices the
        // output here, nothing else may request one.
        if self.startup_diagnostics == StartupDiagnosticsState::Pending {
            self.request_redraw();
        }
    }

    fn handle_focus_changed(&mut self, focused: bool) {
        if !focused {
            self.handle_pointer_departure();
            return;
        }
        if !self.refresh_display_state(
            "window regained focus",
            gpu::SurfaceCapabilities::MayHaveChanged,
            RuntimeError::DisplayFocus,
        ) {
            return;
        }
        self.note_pointer_activity(Instant::now());
    }

    fn handle_file_dropped(&mut self, id: DataTransferId) {
        if let Some(pending) = self.pending_drop.as_mut()
            && pending.id == id
        {
            pending.dropped = true;
            self.finish_pending_drop_if_ready();
        }
    }

    fn handle_file_drag_left(&mut self, id: DataTransferId) {
        if self
            .pending_drop
            .as_ref()
            .is_some_and(|pending| pending.id == id)
        {
            self.pending_drop = None;
        }
    }

    fn handle_data_transfer_received(
        &mut self,
        id: DataTransferId,
        serial: AsyncRequestSerial,
        value: &dyn TypedData,
    ) {
        if let Some(pending) = self.pending_drop.as_mut()
            && pending.id == id
            && pending.fetch_serial == serial
        {
            let data = match dropped_file_paths(value) {
                Ok(paths) => first_image_path(&paths)
                    .map_or(PendingDropData::Unsupported, PendingDropData::Path),
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Deadlock
                    ) =>
                {
                    // winit re-delivers DataTransferReceived. A new drag replaces pending state.
                    return;
                }
                Err(error) => {
                    tracing::warn!(%error, "failed to decode dropped file paths");
                    PendingDropData::Unreadable
                }
            };
            pending.data = Some(data);
            self.finish_pending_drop_if_ready();
        }
    }

    fn handle_pointer_departure(&mut self) {
        self.primary_click.cancel();
        self.stop_dragging();
        self.show_cursor_without_timeout();
    }

    fn handle_pointer_entered(&mut self, position: PhysicalPosition<f64>) {
        self.cursor_position = Some(position);
        self.note_pointer_activity(Instant::now());
    }

    fn handle_pointer_moved(&mut self, position: PhysicalPosition<f64>) {
        self.cursor_position = Some(position);
        self.primary_click.move_to(position);
        if self.is_dragging {
            if let (Some(previous), Some(gpu)) = (self.last_drag_position, self.gpu.as_mut()) {
                gpu.pan_by(position.x - previous.x, position.y - previous.y);
            }
            self.last_drag_position = Some(position);
        }
        self.note_pointer_activity(Instant::now());
    }

    fn handle_pointer_button(&mut self, state: ElementState, button: &ButtonSource) {
        if matches!(button, ButtonSource::Mouse(MouseButton::Left)) {
            self.handle_primary_pointer_button(state);
        }
        self.note_pointer_activity(Instant::now());
    }

    fn handle_mouse_wheel(&mut self, delta: MouseScrollDelta) {
        self.note_pointer_activity(Instant::now());
        match delta {
            // Winit generally reports discrete mouse wheels in lines and touchpad scrolling in
            // pixels. Keeping line scrolling as zoom and pixel scrolling as pan avoids treating a
            // two-finger touchpad pan as zoom. A smooth-scroll mouse that only reports pixels will
            // pan as well because Winit does not expose the input source here.
            // see https://github.com/rust-windowing/winit/issues/4315.
            MouseScrollDelta::LineDelta(_, vertical) => {
                let amount = f64::from(vertical) * WHEEL_LOG_ZOOM_PER_LINE;
                if let (Some(position), Some(gpu)) = (self.cursor_position, self.gpu.as_mut()) {
                    gpu.zoom_at(position, amount.exp());
                }
            }
            MouseScrollDelta::PixelDelta(delta) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.pan_by(delta.x, delta.y);
                }
            }
            _ => {}
        }
    }

    fn apply_pinch_delta(&mut self, delta: f64) {
        let factor = 1.0 + delta;
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }

        let direction = if factor > 1.0 {
            PinchDirection::In
        } else if factor < 1.0 {
            PinchDirection::Out
        } else {
            return;
        };

        // Continuing into the stop stays at fit. Reversing releases it.
        if self.pinch_fit_block == Some(direction) {
            return;
        }
        self.pinch_fit_block = None;

        let anchor = self.zoom_anchor();
        if let (Some(gpu), Some(anchor)) = (self.gpu.as_mut(), anchor)
            && gpu.zoom_at(anchor, factor)
        {
            self.pinch_fit_block = Some(direction);
        }
    }

    // A single pinch may return from fit, but cannot cross through it.
    fn handle_pinch_gesture(&mut self, delta: f64, phase: TouchPhase) {
        self.note_pointer_activity(Instant::now());

        if phase == TouchPhase::Started {
            self.pinch_fit_block = None;
        }

        // Started and Ended may carry real magnification on macOS. Wayland sends zero there.
        if phase != TouchPhase::Cancelled {
            self.apply_pinch_delta(delta);
        }

        if matches!(phase, TouchPhase::Ended | TouchPhase::Cancelled) {
            self.pinch_fit_block = None;
        }
    }

    fn handle_pan_gesture(&mut self, delta: PhysicalPosition<f32>) {
        self.note_pointer_activity(Instant::now());
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.pan_by(f64::from(delta.x), f64::from(delta.y));
        }
    }

    fn handle_primary_pointer_button(&mut self, state: ElementState) {
        match state {
            ElementState::Pressed => {
                // Capture the current scale so drag slop stays stable for this press.
                let scale_factor = self.scale_factor();
                self.primary_click
                    .press(Instant::now(), self.cursor_position, scale_factor);
                self.is_dragging = self.session.has_loaded_image();
                self.last_drag_position =
                    self.is_dragging.then_some(self.cursor_position).flatten();
                self.update_cursor();
            }
            ElementState::Released => {
                // Resolve on release so this press has a chance to become a drag first.
                self.stop_dragging();
                if self.primary_click.release() {
                    self.toggle_fullscreen();
                }
            }
        }
    }

    fn handle_keyboard_input(&mut self, event: &KeyEvent) {
        if event.state != ElementState::Pressed || event.repeat {
            return;
        }
        if let Some(action) = keyboard_action(event.physical_key, self.modifiers, self.fullscreen) {
            self.handle_keyboard_action(action);
        }
    }

    fn handle_redraw(&mut self) {
        // Present the current UI, also where a live resize redraws without
        // returning to the event loop's idle point. This frame shows it, so
        // no other redraw is needed.
        self.run_due_ui_passes(Instant::now());
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };
        let render_result = gpu.render();
        if self.startup_diagnostics == StartupDiagnosticsState::Pending
            && let Some(report) = gpu.startup_diagnostics_report()
        {
            diagnostics::print_report("startup", &report);
            self.startup_diagnostics = StartupDiagnosticsState::Finished;
        }
        let display_refresh = match render_result {
            Err(error) => {
                self.session.cancel_pending_presentation();
                self.fail(RuntimeError::Render(error));
                None
            }
            Ok(outcome) => {
                if outcome.presented
                    && let Some((path, opening)) = self.session.finish_presentation()
                {
                    let opening_time = opening.started.elapsed();
                    tracing::info!(
                        path = %path.display(),
                        purpose = "demand",
                        request = opening.request_kind(),
                        selection_generation = opening.generation,
                        direction = ?opening.direction,
                        cache_hit = opening.cache_hit,
                        width = opening.width,
                        height = opening.height,
                        decode_ms = milliseconds(opening.decode_time),
                        first_present_ms = milliseconds(opening_time),
                        "image opening completed"
                    );
                    if self.gpu_options.diagnostics {
                        let report = format!(
                            "  path: {}\n  request: {}\n  selection generation: {}\n  cache hit: {}\n  dimensions: {}x{}\n  decode: {:.2} ms\n  first presentation submission: {:.2} ms\n{}",
                            path.display(),
                            opening.request_kind(),
                            opening.generation,
                            opening.cache_hit,
                            opening.width,
                            opening.height,
                            milliseconds(opening.decode_time),
                            milliseconds(opening_time),
                            gpu.image_diagnostics_report(),
                        );
                        diagnostics::print_report("image-presented", &report);
                    }
                }
                Some(outcome.display_refresh)
            }
        };
        if let Some(refresh) = display_refresh {
            self.note_display_refresh(refresh);
        }
        self.sync_to_surface();
    }

    fn shutdown(&mut self) {
        self.session.shutdown();
        if let Some(report) = self.current_image_finished_report("shutdown") {
            diagnostics::print_report("image-finished", &report);
        }
    }

    fn current_image_finished_report(&self, reason: &str) -> Option<String> {
        if !self.gpu_options.diagnostics || !self.session.current_image_was_presented() {
            return None;
        }
        let path = self.session.current_path()?;
        let gpu = self.gpu.as_ref()?;
        Some(format!(
            "  path: {}\n  reason: {reason}\n{}",
            path.display(),
            gpu.image_finished_diagnostics_report(),
        ))
    }
}

fn fullscreen_cursor_hide_deadline(
    fullscreen: FullscreenState,
    is_dragging: bool,
    now: Instant,
) -> Option<Instant> {
    (fullscreen == FullscreenState::Fullscreen && !is_dragging)
        .then_some(now + FULLSCREEN_CURSOR_HIDE_DELAY)
}

fn next_wake_deadline(
    prefetch_deadline: Option<Instant>,
    cursor_hide_deadline: Option<Instant>,
    ui_deadline: Option<Instant>,
) -> Option<Instant> {
    [prefetch_deadline, cursor_hide_deadline, ui_deadline]
        .into_iter()
        .flatten()
        .min()
}

#[derive(Debug)]
enum UserEvent {
    DecodeComplete(Box<DecodeCompletion>),
    FilePickerComplete(FilePickerResult),
    FolderNavigationComplete {
        generation: u64,
        direction: FolderDirection,
        source_path: PathBuf,
        result: Result<Option<FolderPosition>, FolderReadError>,
    },
    NeighborPathsComplete {
        generation: u64,
        anchor_key: ImageKey,
        result: Result<NeighborPaths, FolderReadError>,
    },
    FolderPositionComplete {
        path: PathBuf,
        result: Result<Option<FolderPosition>, FolderReadError>,
    },
    DisplayChanged,
    GpuFailure(gpu::GpuFailure),
    GpuWorkReady,
}

impl Viewer {
    /// Creates the window and its GPU state. Without a `position`, the system
    /// places the window.
    fn create_window(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        position: Option<LogicalPosition<f64>>,
    ) {
        let mut attributes = WindowAttributes::default()
            .with_title(APPLICATION_NAME)
            .with_window_icon(Some(app_icon::window_icon()))
            .with_surface_size(INITIAL_WINDOW_SIZE);
        if let Some(position) = position {
            attributes = attributes.with_position(position);
        }
        #[cfg(target_os = "linux")]
        let attributes = {
            let mut wayland_attributes =
                WindowAttributesWayland::default().with_name(APPLICATION_ID, APPLICATION_ID);
            if let Some(token) = event_loop.read_token_from_env() {
                startup_notify::reset_activation_token_env();
                wayland_attributes = wayland_attributes.with_activation_token(token);
            }
            attributes.with_platform_attributes(Box::new(wayland_attributes))
        };
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::<dyn Window>::from(window),
            Err(error) => {
                self.fail(RuntimeError::WindowCreation(error));
                return;
            }
        };

        let event_sender = self.event_sender.clone();
        let work_event_sender = self.event_sender.clone();
        let display_event_sender = self.event_sender.clone();
        let display_change_pending = Arc::clone(&self.display_change_pending);
        let callbacks = gpu::GpuCallbacks {
            report_failure: Arc::new(move |failure| {
                event_sender.send(UserEvent::GpuFailure(failure));
            }),
            work_ready: Arc::new(move || {
                work_event_sender.send(UserEvent::GpuWorkReady);
            }),
            display_changed: Arc::new(move || {
                // Preserve the latest provider state without building an event backlog.
                if !display_change_pending.swap(true, Ordering::Relaxed) {
                    display_event_sender.send(UserEvent::DisplayChanged);
                }
            }),
        };
        match gpu::initialize(
            wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
                event_loop.owned_display_handle(),
            )),
            &window,
            self.gpu_options,
            callbacks,
        ) {
            Ok(mut gpu) => {
                if let Some(image) = self.session.take_decoded_image()
                    && let Err(error) = gpu.set_image(&image, false)
                {
                    self.session.cancel_pending_presentation();
                    self.fail(RuntimeError::ImageInstall(error));
                    return;
                }
                window.request_redraw();
                self.ui = Some(UiRuntime::new(window.scale_factor()));
                self.gpu = Some(gpu);
                self.window = Some(window);
                self.update_window_title();
                self.start_folder_position_lookup();
                self.update_cursor();
                if let Some(window) = self.window.as_ref() {
                    window.set_cursor_visible(self.cursor_visibility == CursorVisibility::Visible);
                }
                self.sync_image_rendition();
            }
            Err(error) => {
                self.fail(RuntimeError::GpuInitialization(error));
            }
        }
    }

    /// Where the next window goes, so that it does not cover this one exactly.
    /// Only macOS needs this. Other systems spread new windows themselves.
    fn next_window_position(&self) -> Option<LogicalPosition<f64>> {
        if !cfg!(target_os = "macos") {
            return None;
        }
        let window = self.window.as_ref()?;
        let scale_factor = window.scale_factor();
        let frame = window
            .outer_position()
            .ok()?
            .to_logical::<f64>(scale_factor);
        // macOS places a new window by its content, which starts below the
        // title bar.
        let content = window.surface_position().to_logical::<f64>(scale_factor);
        Some(LogicalPosition::new(
            frame.x + content.x + WINDOW_CASCADE_OFFSET,
            frame.y + content.y + WINDOW_CASCADE_OFFSET,
        ))
    }

    /// Whether Finder may open a file here without replacing anything. The file
    /// picker must be closed, as its image would replace the one from Finder.
    #[cfg(target_os = "macos")]
    fn can_take_file(&self) -> bool {
        self.session.is_empty()
            && self.file_picker_state == FilePickerState::Closed
            && self.window_request.is_none()
    }

    /// Handles a move to another output.
    ///
    /// Wayland has no move event for same-scale output transitions. Winit
    /// updates `current_monitor()` on surface enter/leave, but does not expose
    /// that update as an application event. The poll deadline in
    /// [`Self::run_due_work`] ensures this comparison still runs while the
    /// window is otherwise idle.
    #[cfg(target_os = "linux")]
    fn check_wayland_monitor(&mut self) {
        if self
            .gpu
            .as_ref()
            .is_some_and(gpu::GpuState::wayland_monitor_changed)
        {
            self.handle_window_moved();
        }
    }

    /// Runs the work that is due now and returns when more will be due.
    fn run_due_work(&mut self) -> Option<Instant> {
        let now = Instant::now();
        if self
            .session
            .prefetch_deadline()
            .is_some_and(|deadline| now >= deadline)
        {
            self.start_neighbor_lookup();
        }
        self.hide_fullscreen_cursor_if_due(now);
        // Every event ends here, so a notice from any of them reaches the
        // UI. It waits in the session until the UI exists.
        if let Some(ui) = self.ui.as_mut()
            && let Some(notice) = self.session.take_notice()
        {
            ui.show_notice(notice);
        }
        if self.run_due_ui_passes(now) {
            self.request_redraw();
        }

        let prefetch_deadline = self.session.prefetch_deadline();
        let next_deadline = next_wake_deadline(
            prefetch_deadline,
            self.cursor_hide_deadline,
            self.ui.as_ref().and_then(UiRuntime::deadline),
        );

        #[cfg(target_os = "linux")]
        let monitor_poll_needed = self.window.as_ref().is_some_and(|window| {
            self.startup_diagnostics == StartupDiagnosticsState::Pending
                || (self.gpu_options.output_mode != OutputMode::Sdr && window.has_focus())
        });
        #[cfg(target_os = "linux")]
        let next_deadline = if monitor_poll_needed {
            // Only Auto and PQ depend on the active monitor's HDR information.
            // Polling only while focused catches interactive window moves without
            // waking an idle background window or rendering on every poll. The
            // one-shot startup report also polls until Wayland identifies the
            // window's output, including for an explicitly selected SDR surface.
            let monitor_deadline = now + WAYLAND_MONITOR_POLL_INTERVAL;
            Some(next_deadline.map_or(monitor_deadline, |deadline| deadline.min(monitor_deadline)))
        } else {
            next_deadline
        };

        next_deadline
    }

    fn handle_window_event(&mut self, event_loop: &dyn ActiveEventLoop, event: WindowEvent) {
        // The UI sees pointer input first. What it consumes, such as a click
        // on a button or a wheel turn over the sidebar, does not also reach
        // the image.
        let ui_consumed = self
            .ui
            .as_mut()
            .is_some_and(|ui| ui.on_window_event(&event));
        let pointer_over_ui = self.ui.as_ref().is_some_and(UiRuntime::pointer_over_ui);
        match event {
            WindowEvent::CloseRequested => self.set_window_request(WindowRequest::Close),
            WindowEvent::SurfaceResized(size) => {
                self.handle_surface_resized(size, self.scale_factor());
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.handle_scale_factor_changed(scale_factor);
            }
            WindowEvent::Moved(_) => self.handle_window_moved(),
            WindowEvent::Focused(focused) => self.handle_focus_changed(focused),
            WindowEvent::Occluded(false) => self.request_redraw(),
            WindowEvent::DragEntered { id, .. } => self.begin_file_drop(event_loop, id),
            WindowEvent::DragDropped { id, .. } => self.handle_file_dropped(id),
            WindowEvent::DragLeft { id } => self.handle_file_drag_left(id),
            WindowEvent::DataTransferReceived { id, serial, value } => {
                self.handle_data_transfer_received(id, serial, value.as_ref());
            }
            WindowEvent::PointerEntered { position, .. } => self.handle_pointer_entered(position),
            WindowEvent::PointerLeft { .. } => {
                // Without a position, the zoom keys zoom at the center.
                self.cursor_position = None;
                self.handle_pointer_departure();
            }
            WindowEvent::PointerMoved { position, .. } => self.handle_pointer_moved(position),
            // A release always reaches the viewer, so that a drag that
            // started on the image ends even over the UI.
            WindowEvent::PointerButton { state, .. }
                if ui_consumed && state == ElementState::Pressed =>
            {
                self.note_pointer_activity(Instant::now());
            }
            WindowEvent::PointerButton { state, button, .. } => {
                self.handle_pointer_button(state, &button);
            }
            WindowEvent::MouseWheel { .. } if ui_consumed => {
                self.note_pointer_activity(Instant::now());
            }
            WindowEvent::MouseWheel { delta, .. } => self.handle_mouse_wheel(delta),
            WindowEvent::PinchGesture { .. } | WindowEvent::PanGesture { .. }
                if pointer_over_ui =>
            {
                self.note_pointer_activity(Instant::now());
            }
            WindowEvent::PinchGesture { delta, phase, .. } => {
                self.handle_pinch_gesture(delta, phase);
            }
            WindowEvent::PanGesture { delta, .. } => self.handle_pan_gesture(delta),
            WindowEvent::ModifiersChanged(modifiers) => self.modifiers = modifiers.state(),
            // Windows reports held keys again as synthetic presses when a window
            // gets the focus. One press of N would open window after window.
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } => self.handle_keyboard_input(&event),
            WindowEvent::RedrawRequested => self.handle_redraw(),
            _ => {}
        }
    }
}

struct Application<'a> {
    cli: &'a Cli,
    decode_limits: DecodeLimits,
    /// Divided between the viewers.
    decoded_cache_bytes: u64,
    /// The error that closed the last window. [`run`] returns it.
    fatal_error: Option<RuntimeError>,
    /// The files that Finder asks to open.
    #[cfg(target_os = "macos")]
    finder_files: Receiver<Vec<PathBuf>>,
    proxy: EventLoopProxy,
    /// Never empty while the event loop runs.
    viewers: Vec<Viewer>,
}

impl Application<'_> {
    /// Adds a viewer and starts to open `path` in it. Its window follows in
    /// [`Self::create_windows`].
    fn add_viewer(&mut self, path: Option<PathBuf>) -> Result<(), RuntimeError> {
        let mut viewer = Viewer::new(
            self.cli,
            self.decode_limits,
            self.decoded_cache_bytes,
            self.proxy.clone(),
        )?;
        if let Some(path) = path {
            viewer.select_path(path, None);
        }
        self.viewers.push(viewer);
        self.divide_cache_budget();
        Ok(())
    }

    /// Closes a window while others stay open.
    fn remove_viewer(&mut self, index: usize) {
        self.viewers.remove(index).shutdown();
        self.divide_cache_budget();
    }

    fn divide_cache_budget(&mut self) {
        let budget = self.decoded_cache_bytes / u64_from_usize(self.viewers.len());
        for viewer in &mut self.viewers {
            viewer.session.set_cache_budget(budget);
        }
    }

    /// Creates the windows of new viewers, each placed next to the one before.
    fn create_windows(&mut self, event_loop: &dyn ActiveEventLoop) {
        let mut previous: Option<&Viewer> = None;
        for viewer in &mut self.viewers {
            // A viewer that failed is about to be closed.
            if viewer.window.is_none() && viewer.window_request.is_none() {
                let position = previous.and_then(Viewer::next_window_position);
                viewer.create_window(event_loop, position);
            }
            previous = Some(viewer);
        }
    }

    /// Opens every image in its own window. A window that is still empty is
    /// used first.
    #[cfg(target_os = "macos")]
    fn open_finder_files(&mut self, mut paths: Vec<PathBuf>) {
        tracing::info!(
            path_count = paths.len(),
            "received macOS open-document event"
        );
        paths.retain(|path| files::is_supported_image(path));
        let image_count = paths.len();
        paths.truncate(MAX_FILES_PER_OPEN);
        for path in paths {
            if let Some(viewer) = self
                .viewers
                .iter_mut()
                .find(|viewer| viewer.can_take_file())
            {
                viewer.select_path(path, None);
                if let Some(window) = viewer.window.as_ref() {
                    window.set_minimized(false);
                    window.focus_window();
                }
            } else if let Err(error) = self.add_viewer(Some(path)) {
                self.report_window_failure(&error, NEW_WINDOW_FAILURE);
                return;
            }
        }
        if image_count == 0 {
            self.notify(Notice::error(
                "Failed to open the files: no supported image",
            ));
        } else if image_count > MAX_FILES_PER_OPEN {
            self.notify(Notice::info(format!(
                "Opened the first {MAX_FILES_PER_OPEN} of {image_count} images"
            )));
        }
    }

    /// Does what the viewers asked for. An error closes only its own window,
    /// unless that is the last one.
    fn handle_window_requests(&mut self, event_loop: &dyn ActiveEventLoop) {
        while let Some(index) = self
            .viewers
            .iter()
            .position(|viewer| viewer.window_request.is_some())
        {
            let Some(request) = self.viewers[index].window_request.take() else {
                break;
            };
            let is_last = self.viewers.len() == 1;
            match request {
                WindowRequest::New => {
                    if let Err(error) = self.add_viewer(None) {
                        self.report_window_failure(&error, NEW_WINDOW_FAILURE);
                    }
                    self.create_windows(event_loop);
                }
                // The last viewer stays until the event loop has ended.
                WindowRequest::Close if is_last => event_loop.exit(),
                // An open file picker would keep the closed window on the screen.
                WindowRequest::Close
                    if self.viewers[index].file_picker_state == FilePickerState::Open => {}
                WindowRequest::Close => self.remove_viewer(index),
                WindowRequest::Fail(error) if is_last => {
                    self.fatal_error = Some(error);
                    event_loop.exit();
                }
                WindowRequest::Fail(error) => {
                    let message = if self.viewers[index].window.is_some() {
                        "Failed to update a window, so it was closed"
                    } else {
                        NEW_WINDOW_FAILURE
                    };
                    self.remove_viewer(index);
                    self.report_window_failure(&error, message);
                }
            }
        }
    }

    fn report_window_failure(&mut self, error: &RuntimeError, message: &str) {
        tracing::error!(category = error.category(), %error, "{message}");
        self.notify(Notice::error(message));
    }

    /// Shows `notice` in the focused window, or else in the newest one. A new
    /// viewer without a window yet counts as focused, as its window will be.
    fn notify(&mut self, notice: Notice) {
        let focused = self.viewers.iter().rposition(|viewer| {
            viewer
                .window
                .as_ref()
                .is_none_or(|window| window.has_focus())
        });
        let index = focused.unwrap_or(self.viewers.len() - 1);
        self.viewers[index].session.notify(notice);
    }
}

impl ApplicationHandler for Application<'_> {
    fn can_create_surfaces(&mut self, event_loop: &dyn ActiveEventLoop) {
        // Tabs would hide the images that are opened to compare them.
        #[cfg(target_os = "macos")]
        event_loop.set_allows_automatic_window_tabbing(false);
        self.create_windows(event_loop);
    }

    fn proxy_wake_up(&mut self, _event_loop: &dyn ActiveEventLoop) {
        #[cfg(target_os = "macos")]
        while let Ok(paths) = self.finder_files.try_recv() {
            self.open_finder_files(paths);
        }
        for viewer in &mut self.viewers {
            while let Ok(event) = viewer.event_receiver.try_recv() {
                viewer.handle_user_event(event);
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &dyn ActiveEventLoop) {
        // This can fail, so it runs before the window requests are handled.
        #[cfg(target_os = "linux")]
        for viewer in &mut self.viewers {
            viewer.check_wayland_monitor();
        }
        // Every event ends here. So apart from the first windows, all are
        // opened and closed in this one place.
        self.create_windows(event_loop);
        self.handle_window_requests(event_loop);
        let next_deadline = self
            .viewers
            .iter_mut()
            .filter_map(Viewer::run_due_work)
            .min();
        event_loop
            .set_control_flow(next_deadline.map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
    }

    fn window_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let viewer = self.viewers.iter_mut().find(|viewer| {
            viewer
                .window
                .as_ref()
                .is_some_and(|window| window.id() == window_id)
        });
        if let Some(viewer) = viewer {
            viewer.handle_window_event(event_loop, event);
        }
    }
}

pub(super) fn run(cli: &Cli) -> Result<(), AppError> {
    #[cfg(target_os = "linux")]
    require_native_wayland()?;
    let total_memory_bytes = total_system_memory_bytes()?;
    let decode_limits = DecodeLimits::from_total_memory_bytes(total_memory_bytes);
    let decoded_cache_bytes = cli.cache.map_or_else(
        || automatic_decoded_cache_bytes(total_memory_bytes),
        mib_to_bytes,
    );
    log_startup_options(cli, decoded_cache_bytes);

    let mut event_loop_builder = EventLoop::builder();
    #[cfg(target_os = "linux")]
    event_loop_builder.with_wayland();
    let mut event_loop = event_loop_builder.build()?;

    let proxy = event_loop.create_proxy();
    #[cfg(target_os = "macos")]
    let (finder_sender, finder_files) = mpsc::channel();
    #[cfg(target_os = "macos")]
    let _open_files = {
        let proxy = proxy.clone();
        let open_files = winit_macos_open::OpenFiles::install(move |paths| {
            if finder_sender.send(paths).is_ok() {
                proxy.wake_up();
            }
        });
        if open_files.is_none() {
            tracing::warn!("macOS open-document handling is unavailable");
        }
        open_files
    };
    let mut application = Application {
        cli,
        decode_limits,
        decoded_cache_bytes,
        fatal_error: None,
        #[cfg(target_os = "macos")]
        finder_files,
        proxy,
        viewers: Vec::new(),
    };
    // Only the command line can supply a relative path. The file picker,
    // drops, and folder navigation give absolute ones.
    application.add_viewer(cli.image.as_deref().map(absolute_path))?;

    let event_loop_result = event_loop
        .run_on_demand_ext()
        .expect("every desktop winit backend supports running on demand")
        .run_app_on_demand(&mut application);
    for viewer in &mut application.viewers {
        viewer.shutdown();
    }
    event_loop_result?;
    application
        .fatal_error
        .map_or(Ok(()), |error| Err(error.into()))
}

fn log_startup_options(cli: &Cli, decoded_cache_bytes: u64) {
    let image = cli
        .image
        .as_ref()
        .map_or("(none)", |path| path.to_str().unwrap_or("(non-UTF-8 path)"));
    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        image,
        output = cli.output.as_str(),
        background = cli.background.as_str(),
        hdr_reference_white_nits = HDR_REFERENCE_WHITE_NITS,
        decoded_cache_mib = decoded_cache_bytes / BYTES_PER_MIB,
        decoded_cache_automatic = cli.cache.is_none(),
        gpu_memory_mib = cli.gpu_memory,
        diagnostics = cli.diagnostics,
        asynchronous_image_loading = cli.image.is_some(),
        "starting xl-view"
    );
}

#[cfg(target_os = "linux")]
fn require_native_wayland() -> Result<(), AppError> {
    let display_name = std::env::var_os("WAYLAND_DISPLAY");
    let inherited_socket = std::env::var_os("WAYLAND_SOCKET");

    if has_wayland_endpoint(display_name.as_deref(), inherited_socket.as_deref()) {
        Ok(())
    } else {
        Err(AppError::NoNativeWayland)
    }
}

#[cfg(target_os = "linux")]
fn has_wayland_endpoint(display_name: Option<&OsStr>, inherited_socket: Option<&OsStr>) -> bool {
    [display_name, inherited_socket]
        .into_iter()
        .flatten()
        .any(|value| !value.is_empty())
}

#[cfg(test)]
mod tests;
