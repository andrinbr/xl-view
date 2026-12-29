//! Runs egui passes only after input or a change and for animations, and asks
//! for a redraw only when a pass painted something new. Moving the pointer
//! over the image therefore costs a pass but no extra frame.

use std::time::{Duration, Instant};

use egui::epaint::ClippedShape;
use egui::{Context, ViewportId};
use winit::cursor::CursorIcon;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;

use super::input::EguiInput;
use super::theme;
use super::view::{self, Action, Screen, Toast};
use super::{Notice, Progress};
use crate::gpu::{BlurPanel, UiFrame};

/// Animations run passes at most this often. Redraws follow the display.
const MIN_REPAINT_INTERVAL: Duration = Duration::from_millis(8);

pub struct UiRuntime {
    ctx: Context,
    input: EguiInput,
    /// Input arrived or something the UI shows changed.
    pass_requested: bool,
    /// When egui asked to run again, for animations and the toolbar's fade.
    repaint_at: Option<Instant>,
    /// What the last drawn pass painted.
    shapes: Vec<ClippedShape>,
    /// The latest notice and when it came. The view hides it once its
    /// time is up.
    notice: Option<(Notice, Instant)>,
}

pub struct UiPass {
    pub actions: Vec<Action>,
    /// The pass to draw, when it looks different from the last one.
    pub frame: Option<UiFrame>,
    /// In physical pixels.
    pub panels: Vec<BlurPanel>,
    /// In physical pixels.
    pub blur_radius: f32,
    /// egui's cursor, while the pointer is over the UI.
    pub cursor: Option<CursorIcon>,
}

impl UiRuntime {
    pub fn new(scale_factor: f64) -> Self {
        let ctx = Context::default();
        theme::install(&ctx);
        Self {
            ctx,
            input: EguiInput::new(scale_factor),
            pass_requested: true,
            repaint_at: None,
            shapes: Vec::new(),
            notice: None,
        }
    }

    pub fn set_scale_factor(&mut self, scale_factor: f64) {
        self.input.set_scale_factor(scale_factor);
        self.request_pass();
    }

    /// Queues `event` for the UI. Returns whether the UI consumes it, so the
    /// viewer should not also pan, zoom or click.
    pub fn on_window_event(&mut self, event: &WindowEvent) -> bool {
        let consumed = self.input.on_window_event(&self.ctx, event);
        if self.input.has_events() {
            self.pass_requested = true;
        }
        consumed
    }

    /// Whether the pointer is over the UI, judged by its latest position.
    pub fn pointer_over_ui(&self) -> bool {
        self.input.pointer_over_ui(&self.ctx)
    }

    /// Whether the pointer is over the UI or busy with it, such as while it
    /// drags the slider.
    pub fn has_pointer(&self) -> bool {
        self.pointer_over_ui() || self.ctx.egui_is_using_pointer()
    }

    /// Shows `notice` in a toast. It replaces the one shown before.
    pub fn show_notice(&mut self, notice: Notice) {
        self.notice = Some((notice, Instant::now()));
        self.request_pass();
    }

    /// Runs a pass at the next opportunity, after something it shows changed.
    pub fn request_pass(&mut self) {
        self.pass_requested = true;
    }

    pub fn is_due(&self, now: Instant) -> bool {
        self.pass_requested || self.repaint_at.is_some_and(|at| now >= at)
    }

    /// When the next pass is due without new input.
    pub const fn deadline(&self) -> Option<Instant> {
        self.repaint_at
    }

    /// Runs one egui pass over `screen`.
    pub fn run(
        &mut self,
        size: PhysicalSize<u32>,
        screen: &Screen<'_>,
        progress: Option<&Progress>,
    ) -> UiPass {
        self.pass_requested = false;
        let toast = self.notice.as_ref().map(|(notice, shown)| Toast {
            notice,
            age: shown.elapsed(),
        });
        let mut view_output = view::ViewOutput::default();
        let output = self.ctx.run_ui(self.input.take(size), |ui| {
            // egui may run the pass again to fix the layout. Only the first
            // run gets the input, so a click there must not get lost. The
            // panels come from the last run, which is the one shown.
            let pass = view::show(ui.ctx(), screen, toast.as_ref(), progress);
            view_output.actions.extend(pass.actions);
            view_output.panels = pass.panels;
        });
        let repaint_delay = output
            .viewport_output
            .get(&ViewportId::ROOT)
            .map_or(Duration::MAX, |viewport| viewport.repaint_delay);
        // egui says when it wants to run again, for example for a fade. It
        // says Duration::MAX when it does not, and then there is no deadline.
        self.repaint_at = Instant::now().checked_add(repaint_delay.max(MIN_REPAINT_INTERVAL));

        let pixels_per_point = output.pixels_per_point;
        // Dragging the slider past the sidebar's edge keeps its cursor.
        let cursor = (self.ctx.is_pointer_over_egui() || self.ctx.egui_is_using_pointer())
            .then(|| winit_cursor(output.platform_output.cursor_icon));
        // Most passes after input paint the same shapes as before, such as
        // when the pointer moves over the image. Those need no new frame.
        // New font glyphs or images always do.
        let frame =
            (output.shapes != self.shapes || !output.textures_delta.is_empty()).then(|| {
                self.shapes.clone_from(&output.shapes);
                UiFrame {
                    primitives: self.ctx.tessellate(output.shapes, pixels_per_point),
                    textures_delta: output.textures_delta,
                    pixels_per_point,
                }
            });
        UiPass {
            actions: view_output.actions,
            frame,
            // The shader works in physical pixels, egui in points.
            panels: view_output
                .panels
                .iter()
                .map(|panel| BlurPanel {
                    left: panel.rect.left() * pixels_per_point,
                    top: panel.rect.top() * pixels_per_point,
                    right: panel.rect.right() * pixels_per_point,
                    bottom: panel.rect.bottom() * pixels_per_point,
                    corner_radius: panel.corner_radius * pixels_per_point,
                    opacity: panel.opacity,
                })
                .collect(),
            blur_radius: view::BLUR_RADIUS * pixels_per_point,
            cursor,
        }
    }
}

fn winit_cursor(icon: egui::CursorIcon) -> CursorIcon {
    match icon {
        egui::CursorIcon::PointingHand => CursorIcon::Pointer,
        egui::CursorIcon::Text => CursorIcon::Text,
        // Windows has no open hand. Like the image, see `image_cursor`, it
        // shows the normal arrow there until a drag starts.
        #[cfg(target_os = "windows")]
        egui::CursorIcon::Grab => CursorIcon::Default,
        #[cfg(not(target_os = "windows"))]
        egui::CursorIcon::Grab => CursorIcon::Grab,
        egui::CursorIcon::Grabbing => CursorIcon::Grabbing,
        egui::CursorIcon::NotAllowed => CursorIcon::NotAllowed,
        _ => CursorIcon::Default,
    }
}

#[cfg(test)]
mod tests {
    use winit::dpi::PhysicalPosition;
    use winit::event::PointerSource;
    use xl_view::decode::HISTOGRAM_BINS;

    use super::*;
    use crate::cli::{BackgroundMode, ToolbarMode};
    use crate::ui::view::{ImageView, OutputStatusLine};
    use crate::ui::{InfoRow, InfoSection, InfoSectionKind};

    const SIZE: PhysicalSize<u32> = PhysicalSize::new(1200, 800);

    fn sections() -> Vec<InfoSection> {
        vec![InfoSection {
            kind: InfoSectionKind::Source,
            rows: vec![
                InfoRow::Text("Range".to_owned(), "HDR (PQ transfer)".to_owned()),
                InfoRow::Histogram {
                    bins: [3; HISTOGRAM_BINS],
                    intensity_target: None,
                },
            ],
        }]
    }

    fn image(sections: &[InfoSection]) -> Screen<'_> {
        Screen::Image(ImageView {
            file_name: "image.jxl",
            position: Some((1, 2)),
            info_visible: true,
            sections,
            status: OutputStatusLine {
                hdr_output: false,
                detail: "Display is in SDR mode",
                warnings: &["HDR image shown in standard range"],
            },
            exposure_stops: 0.0,
            background: BackgroundMode::Black,
            toolbar: ToolbarMode::Auto,
        })
    }

    /// Whether the pass drew. Its textures are dropped as handled.
    fn drew(pass: UiPass) -> bool {
        pass.frame
            .map(|mut frame| frame.textures_delta.clear())
            .is_some()
    }

    fn pointer_moved(x: f64, y: f64) -> WindowEvent {
        WindowEvent::PointerMoved {
            device_id: None,
            position: PhysicalPosition::new(x, y),
            primary: true,
            source: PointerSource::Mouse,
        }
    }

    #[test]
    fn an_unchanged_ui_draws_once_and_then_sleeps() {
        for screen_sections in [Some(sections()), None] {
            let mut ui = UiRuntime::new(1.0);
            let screen = screen_sections.as_deref().map_or(Screen::Welcome, image);
            assert!(ui.is_due(Instant::now()));
            assert!(drew(ui.run(SIZE, &screen, None)));
            // Nothing changed, so nothing is drawn and no pass is scheduled.
            assert!(!drew(ui.run(SIZE, &screen, None)));
            assert_eq!(ui.deadline(), None);
            assert!(!ui.is_due(Instant::now()));
        }
    }

    #[test]
    fn a_reopened_sidebar_appears_in_its_first_pass() {
        let sections = sections();
        let open = image(&sections);
        let Screen::Image(view) = image(&sections) else {
            unreachable!()
        };
        let closed = Screen::Image(ImageView {
            info_visible: false,
            ..view
        });
        let mut ui = UiRuntime::new(1.0);
        for screen in [&open, &closed, &open] {
            assert!(drew(ui.run(SIZE, screen, None)));
            // Nothing is left to show in a later pass.
            assert!(!drew(ui.run(SIZE, screen, None)));
        }
    }

    #[test]
    fn pointer_movement_over_the_image_draws_only_when_the_toolbar_appears() {
        let sections = sections();
        let screen = image(&sections);
        let mut ui = UiRuntime::new(1.0);
        drew(ui.run(SIZE, &screen, None));

        assert!(!ui.on_window_event(&pointer_moved(300.0, 300.0)));
        assert!(ui.is_due(Instant::now()));
        assert!(drew(ui.run(SIZE, &screen, None)));
        // Let the toolbar's fade-in finish.
        while ui
            .deadline()
            .is_some_and(|at| at <= Instant::now() + Duration::from_millis(500))
        {
            drew(ui.run(SIZE, &screen, None));
        }
        ui.on_window_event(&pointer_moved(310.0, 300.0));
        assert!(!drew(ui.run(SIZE, &screen, None)));
        // The toolbar will hide later, without input.
        assert!(ui.deadline().is_some());
        assert!(!ui.pointer_over_ui());
    }

    #[test]
    fn a_notice_shows_until_its_time_is_up() {
        let mut ui = UiRuntime::new(1.0);
        drew(ui.run(SIZE, &Screen::Welcome, None));
        ui.show_notice(Notice::info("No next image in this folder"));
        assert!(ui.is_due(Instant::now()));
        let pass = ui.run(SIZE, &Screen::Welcome, None);
        assert_eq!(pass.panels.len(), 1);
        drew(pass);
        // The fade in runs more passes.
        assert!(ui.deadline().is_some());
        // Once its time is up, the toast is gone and no pass is scheduled.
        let (_, shown) = ui.notice.as_mut().unwrap();
        *shown = shown.checked_sub(Duration::from_secs(10)).unwrap();
        // egui runs one more pass after a pass that asked for a repaint.
        for _ in 0..2 {
            let pass = ui.run(SIZE, &Screen::Welcome, None);
            assert_eq!(pass.panels, []);
            drew(pass);
        }
        assert_eq!(ui.deadline(), None);
    }

    #[test]
    fn progress_appears_after_a_delay_and_resumes_after_a_notice() {
        let mut ui = UiRuntime::new(1.0);
        // The panels, and whether another pass is scheduled.
        let run = |ui: &mut UiRuntime, seconds: Option<u64>| {
            let progress = seconds.map(|seconds| Progress {
                text: "Still opening image.jxl…".to_owned(),
                age: Duration::from_secs(seconds),
            });
            // egui runs one more pass after a pass that asked for a repaint.
            drew(ui.run(SIZE, &Screen::Welcome, progress.as_ref()));
            let pass = ui.run(SIZE, &Screen::Welcome, progress.as_ref());
            let panels = pass.panels.len();
            drew(pass);
            (panels, ui.deadline().is_some())
        };
        assert_eq!(run(&mut ui, Some(2)), (0, true));
        // Done before the toast was due.
        assert_eq!(run(&mut ui, None), (0, false));
        assert_eq!(run(&mut ui, Some(6)), (1, false));
        ui.show_notice(Notice::info("Toolbar pinned"));
        assert_eq!(run(&mut ui, Some(6)), (1, true));
        let (_, shown) = ui.notice.as_mut().unwrap();
        *shown = shown.checked_sub(Duration::from_secs(10)).unwrap();
        assert_eq!(run(&mut ui, Some(6)), (1, false));
        assert_eq!(run(&mut ui, None), (0, false));
    }

    #[test]
    fn the_sidebar_takes_the_wheel_and_clicks_over_it() {
        let sections = sections();
        let screen = image(&sections);
        let mut ui = UiRuntime::new(2.0);
        drew(ui.run(SIZE, &screen, None));
        // In physical pixels at scale 2: the sidebar covers the right edge.
        ui.on_window_event(&pointer_moved(1150.0, 400.0));
        assert!(ui.pointer_over_ui());
        let wheel = WindowEvent::MouseWheel {
            device_id: None,
            delta: winit::event::MouseScrollDelta::LineDelta(0.0, 1.0),
            phase: winit::event::TouchPhase::Moved,
            source: winit::event::ScrollSource::Wheel,
        };
        assert!(ui.on_window_event(&wheel));
        ui.on_window_event(&pointer_moved(100.0, 400.0));
        assert!(!ui.on_window_event(&wheel));
    }
}
