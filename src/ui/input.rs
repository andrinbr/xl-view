//! Translates winit 0.31 window events into egui input.
//!
//! egui-winit still targets winit 0.30, so this covers what the UI needs:
//! pointer, buttons, wheel, modifiers and focus. Keyboard input stays with
//! the viewer's shortcuts. Giving it to egui as well would let a focused
//! widget act on the same keys, such as the arrows that change images.

use std::time::Instant;

use egui::{
    Event, Modifiers, MouseWheelSource, MouseWheelUnit, Order, PointerButton, Pos2, RawInput, Rect,
    TouchPhase, ViewportId, pos2, vec2,
};
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{ButtonSource, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::keyboard::ModifiersState;

pub struct EguiInput {
    events: Vec<Event>,
    focused: bool,
    modifiers: Modifiers,
    /// The latest pointer position, which egui only learns in its next pass.
    pointer: Option<Pos2>,
    /// The buttons that egui saw pressed and not yet released.
    pressed: Vec<PointerButton>,
    scale_factor: f32,
    start: Instant,
}

impl EguiInput {
    pub fn new(scale_factor: f64) -> Self {
        Self {
            events: Vec::new(),
            focused: true,
            modifiers: Modifiers::NONE,
            pointer: None,
            pressed: Vec::new(),
            scale_factor: narrow(scale_factor),
            start: Instant::now(),
        }
    }

    pub fn set_scale_factor(&mut self, scale_factor: f64) {
        self.scale_factor = narrow(scale_factor);
    }

    /// Queues `event` for egui. Returns `true` when egui consumes it, so the
    /// viewer should not also pan, zoom or click.
    pub fn on_window_event(&mut self, ctx: &egui::Context, event: &WindowEvent) -> bool {
        match event {
            WindowEvent::PointerMoved { position, .. }
            | WindowEvent::PointerEntered { position, .. } => {
                let position = self.points(*position);
                self.pointer = Some(position);
                self.events.push(Event::PointerMoved(position));
                // Only a drag that started on a widget, such as the slider,
                // belongs to the UI. A drag of the image that crosses the UI
                // keeps panning.
                ctx.egui_is_using_pointer()
            }
            WindowEvent::PointerLeft { .. } => {
                self.pointer = None;
                self.events.push(Event::PointerGone);
                false
            }
            WindowEvent::PointerButton {
                state,
                position,
                button: ButtonSource::Mouse(button),
                ..
            } => {
                let Some(button) = pointer_button(*button) else {
                    return false;
                };
                let position = self.points(*position);
                self.pointer = Some(position);
                let pressed = *state == ElementState::Pressed;
                // A press belongs to the UI or to the image, judged by where
                // it starts. egui only gets the UI's presses and their
                // releases. egui finds the widget under the pointer once per
                // pass, at its last position. So a press on the image could
                // otherwise grab the slider if the pointer reaches it before
                // the next pass.
                if pressed {
                    // Judged by this event's own position. egui still knows
                    // the position of its last pass, which can be older.
                    if !over_ui(ctx, position) && !ctx.egui_is_using_pointer() {
                        return false;
                    }
                    self.pressed.push(button);
                } else if let Some(index) = self.pressed.iter().position(|down| *down == button) {
                    self.pressed.swap_remove(index);
                } else {
                    return false;
                }
                self.events.push(Event::PointerButton {
                    pos: position,
                    button,
                    pressed,
                    modifiers: self.modifiers,
                });
                true
            }
            WindowEvent::MouseWheel { delta, .. } => {
                // A wheel over the image is not for egui. Otherwise it would
                // also scroll the sidebar, if the pointer moves onto it
                // before the next pass.
                if !self.pointer_over_ui(ctx) {
                    return false;
                }
                let (unit, delta) = match *delta {
                    MouseScrollDelta::LineDelta(x, y) => (MouseWheelUnit::Line, vec2(x, y)),
                    MouseScrollDelta::PixelDelta(p) => {
                        let p = self.points(p);
                        (MouseWheelUnit::Point, vec2(p.x, p.y))
                    }
                    _ => return false,
                };
                self.events.push(Event::MouseWheel {
                    unit,
                    delta,
                    phase: TouchPhase::Move,
                    source: MouseWheelSource::Unknown,
                    modifiers: self.modifiers,
                });
                true
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = egui_modifiers(modifiers.state());
                self.events.push(Event::ModifiersChanged(self.modifiers));
                false
            }
            WindowEvent::Focused(focused) => {
                self.focused = *focused;
                self.events.push(Event::WindowFocused(*focused));
                if !focused {
                    // egui forgets its modifiers here too.
                    self.modifiers = Modifiers::NONE;
                    self.release_buttons();
                }
                false
            }
            _ => false,
        }
    }

    /// The release of a button that is down when the window loses focus may
    /// never arrive. egui would then keep dragging, such as the slider when
    /// the pointer comes back. So release the buttons now, like the viewer
    /// ends a drag of the image.
    fn release_buttons(&mut self) {
        if self.pressed.is_empty() {
            return;
        }
        // egui counts a release as a click when the pointer barely moved.
        // A move far away first makes it the end of a drag, which does
        // nothing. A held button such as Next then does not fire.
        let away = pos2(-10_000.0, -10_000.0);
        self.events.push(Event::PointerMoved(away));
        for button in std::mem::take(&mut self.pressed) {
            self.events.push(Event::PointerButton {
                pos: away,
                button,
                pressed: false,
                modifiers: Modifiers::NONE,
            });
        }
        self.events.push(Event::PointerGone);
    }

    /// Whether the pointer is over UI drawn in the last pass, judged by its
    /// latest position.
    pub fn pointer_over_ui(&self, ctx: &egui::Context) -> bool {
        self.pointer.is_some_and(|position| over_ui(ctx, position))
    }

    /// Whether events are waiting, so the caller knows to run a UI pass.
    pub fn has_events(&self) -> bool {
        !self.events.is_empty()
    }

    pub fn take(&mut self, size: PhysicalSize<u32>) -> RawInput {
        let mut input = RawInput {
            screen_rect: Some(Rect::from_min_size(
                Pos2::ZERO,
                vec2(to_f32(size.width), to_f32(size.height)) / self.scale_factor,
            )),
            time: Some(self.start.elapsed().as_secs_f64()),
            events: std::mem::take(&mut self.events),
            focused: self.focused,
            ..RawInput::default()
        };
        input
            .viewports
            .entry(ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(self.scale_factor);
        input
    }

    fn points(&self, position: PhysicalPosition<f64>) -> Pos2 {
        pos2(narrow(position.x), narrow(position.y)) / self.scale_factor
    }
}

/// Whether `position` lies on an area drawn in the last pass. The viewer
/// draws only areas, so the background layer means the image.
fn over_ui(ctx: &egui::Context, position: Pos2) -> bool {
    ctx.layer_id_at(position)
        .is_some_and(|layer| layer.order != Order::Background)
}

fn pointer_button(button: MouseButton) -> Option<PointerButton> {
    Some(match button {
        MouseButton::Left => PointerButton::Primary,
        MouseButton::Right => PointerButton::Secondary,
        MouseButton::Middle => PointerButton::Middle,
        MouseButton::Back => PointerButton::Extra1,
        MouseButton::Forward => PointerButton::Extra2,
        _ => return None,
    })
}

fn egui_modifiers(state: ModifiersState) -> Modifiers {
    Modifiers {
        alt: state.alt_key(),
        ctrl: state.control_key(),
        shift: state.shift_key(),
        mac_cmd: cfg!(target_os = "macos") && state.meta_key(),
        command: if cfg!(target_os = "macos") {
            state.meta_key()
        } else {
            state.control_key()
        },
    }
}

#[expect(clippy::cast_possible_truncation)] // Window coordinates and scale factors.
fn narrow(value: f64) -> f32 {
    value as f32
}

#[expect(clippy::cast_precision_loss)] // Window sizes are far below 2^24.
fn to_f32(value: u32) -> f32 {
    value as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_mouse_buttons() {
        assert_eq!(
            pointer_button(MouseButton::Left),
            Some(PointerButton::Primary)
        );
        assert_eq!(
            pointer_button(MouseButton::Right),
            Some(PointerButton::Secondary)
        );
        assert_eq!(
            pointer_button(MouseButton::Forward),
            Some(PointerButton::Extra2)
        );
        assert_eq!(pointer_button(MouseButton::Button6), None);
    }

    #[test]
    fn command_is_control_except_on_macos() {
        let control = egui_modifiers(ModifiersState::CONTROL);
        let meta = egui_modifiers(ModifiersState::META);
        assert!(control.ctrl);
        assert_eq!(control.command, !cfg!(target_os = "macos"));
        assert_eq!(meta.command, cfg!(target_os = "macos"));
    }

    /// Runs one pass with a button on the UI. Returns where it is and
    /// whether it was clicked.
    fn button_pass(ctx: &egui::Context, input: &mut EguiInput) -> (Rect, bool) {
        let mut button = (Rect::NOTHING, false);
        let mut output = ctx.run_ui(input.take(PhysicalSize::new(200, 200)), |ui| {
            egui::Area::new(egui::Id::unique("button"))
                .fixed_pos(pos2(50.0, 50.0))
                .show(ui.ctx(), |ui| {
                    let response = ui.button("Next");
                    button = (response.rect, response.clicked());
                });
        });
        output.textures_delta.clear();
        button
    }

    fn left_button(state: ElementState, position: Pos2) -> WindowEvent {
        WindowEvent::PointerButton {
            device_id: None,
            state,
            position: PhysicalPosition::new(f64::from(position.x), f64::from(position.y)),
            primary: true,
            button: ButtonSource::Mouse(MouseButton::Left),
            is_macos_activation_click: false,
        }
    }

    /// A context and input with a button that can be clicked.
    fn button_ui() -> (egui::Context, EguiInput, Pos2) {
        let ctx = egui::Context::default();
        super::super::theme::install(&ctx);
        let mut input = EguiInput::new(1.0);
        // A new area is shown from its second pass on.
        button_pass(&ctx, &mut input);
        let (button, _) = button_pass(&ctx, &mut input);
        (ctx, input, button.center())
    }

    #[test]
    fn only_presses_that_start_on_the_ui_reach_egui() {
        let (ctx, mut input, button) = button_ui();
        // A press on the image is not egui's, and neither is its release
        // over the button.
        let image = pos2(5.0, 5.0);
        assert!(!input.on_window_event(&ctx, &left_button(ElementState::Pressed, image)));
        assert!(!input.on_window_event(&ctx, &left_button(ElementState::Released, button)));
        assert!(!input.has_events());
        assert!(input.on_window_event(&ctx, &left_button(ElementState::Pressed, button)));
        assert!(input.on_window_event(&ctx, &left_button(ElementState::Released, button)));
        assert!(button_pass(&ctx, &mut input).1);
    }

    #[test]
    fn losing_focus_ends_a_press_without_a_click() {
        let (ctx, mut input, button) = button_ui();
        input.on_window_event(&ctx, &left_button(ElementState::Pressed, button));
        assert!(!button_pass(&ctx, &mut input).1);
        input.on_window_event(&ctx, &WindowEvent::Focused(false));
        assert!(!button_pass(&ctx, &mut input).1);
        assert!(!ctx.input(|i| i.pointer.any_down() || i.focused));
    }

    #[test]
    fn converts_physical_pixels_to_points() {
        let ctx = egui::Context::default();
        let mut input = EguiInput::new(2.0);
        assert_eq!(
            input.points(PhysicalPosition::new(200.0, 100.0)),
            pos2(100.0, 50.0)
        );
        assert!(!input.on_window_event(&ctx, &WindowEvent::Focused(true)));
        assert!(input.has_events());
        let raw = input.take(PhysicalSize::new(800, 600));
        assert_eq!(
            raw.screen_rect,
            Some(Rect::from_min_size(Pos2::ZERO, vec2(400.0, 300.0)))
        );
        assert_eq!(
            raw.viewports[&ViewportId::ROOT].native_pixels_per_point,
            Some(2.0)
        );
        assert!(matches!(
            raw.events.as_slice(),
            [Event::WindowFocused(true)]
        ));
        assert!(!input.has_events());
    }
}
