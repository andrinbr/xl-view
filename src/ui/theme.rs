//! egui theme for XL-View: quiet, frosted panels that sit on the image
//! instead of the look of a desktop tool.
//!
//! Colors are sRGB-encoded `Color32`s, which is what egui expects. egui
//! blends them like in any egui app, and the presentation shader turns the
//! result into linear light. It draws UI white at presentation white.

use std::ops::RangeInclusive;

use egui::epaint::FontColorTransferFunction;
use egui::epaint::text::{FontInsert, FontPriority, InsertFontFamily, VariationCoords};
use egui::style::{ScrollStyle, WidgetVisuals};
use egui::text::LayoutJob;
use egui::{
    Align, Color32, Context, CornerRadius, CursorIcon, FontData, FontFamily, FontId, Frame, Label,
    Margin, Painter, Rangef, Rect, Response, RichText, Sense, Separator, Shadow, Stroke,
    StrokeKind, Style, TextFormat, TextStyle, Theme, Ui, Visuals, pos2, vec2,
};

const FONT_BYTES: &[u8] = include_bytes!("../../assets/fonts/AdwaitaSans-Regular.ttf");

/// The panels' grey, 0.012 in linear light like `EMPTY_STATE_GREY` in
/// presentation.wgsl. Translucent, because the shader frosts the image
/// behind every panel and compresses its highlights.
pub const PANEL: Color32 = Color32::from_rgba_unmultiplied_const(29, 29, 29, 163);
/// Labels and secondary text, such as hints and the app's version.
pub const TEXT_LABEL: Color32 = Color32::from_rgb(195, 201, 210);
/// Values, titles and buttons.
pub const TEXT_VALUE: Color32 = Color32::from_rgb(248, 248, 248);
/// The panels' faint edges and the separators in them.
const HAIRLINE: Color32 = Color32::from_rgba_premultiplied(27, 27, 27, 27);
/// Amber, for problems with the output.
pub const WARNING: Color32 = Color32::from_rgb(232, 182, 92);
/// Dark text on an amber badge.
const WARNING_TEXT: Color32 = Color32::from_rgb(38, 28, 10);

/// The petrol blue of the logo's mountains. The one accent color, used for
/// selected buttons, the slider's fill, and the histogram's peak line and its
/// curve above SDR white. White text on it has a contrast of about 6 to 1.
pub const ACCENT: Color32 = Color32::from_rgb(0x11, 0x6b, 0x84);

const RADIUS_PANEL: u8 = 12;
/// The panels' corner radius in points, for the shader's blur mask.
pub const PANEL_CORNER_RADIUS: f32 = RADIUS_PANEL as f32;
const RADIUS_WIDGET: u8 = 8;
/// Width of the label column in the info sidebar.
const LABEL_WIDTH: f32 = 104.0;
/// The icons before the section titles in the info sidebar.
const SECTION_ICON_SIZE: f32 = 16.0;

egui_phosphor::subset! {
    /// The Phosphor icons the UI uses. Only these are embedded in the binary.
    pub mod icons {
        use bold::{
            CAMERA, CARET_LEFT, CARET_RIGHT, CHART_BAR, IMAGE, INFO, MAP_PIN, MONITOR,
            PUSH_PIN_SIMPLE, USER,
        };
    }
}

/// Installs the fonts and the theme. Call once after creating the context.
pub fn install(ctx: &Context) {
    ctx.add_font(FontInsert::new(
        "adwaita-sans",
        FontData::from_static(FONT_BYTES),
        vec![
            InsertFontFamily {
                family: FontFamily::Proportional,
                priority: FontPriority::Highest,
            },
            // egui has no fonts of its own without its default features.
            // Monospace text uses Adwaita Sans too, so that it never shows as
            // boxes.
            InsertFontFamily {
                family: FontFamily::Monospace,
                priority: FontPriority::Lowest,
            },
        ],
    ));
    // The icons get a family of their own, used through `icons::bold::rich`.
    // They cannot be a fallback for text. Adwaita Sans has glyphs of its own
    // at some of Phosphor's private use codepoints, such as the carets, so
    // behind it those would show instead. In front of it, the blank letters
    // the subset keeps for Phosphor's ligatures would hide lowercase text.
    ctx.add_font(FontInsert::new(
        icons::bold::FONT_NAME,
        FontData::from_static(&icons::bold::FONT),
        vec![InsertFontFamily {
            family: icons::bold::family(),
            priority: FontPriority::Highest,
        }],
    ));
    ctx.set_theme(Theme::Dark);
    ctx.style_mut_of(Theme::Dark, apply);
}

fn apply(style: &mut Style) {
    use FontFamily::{Monospace, Proportional};

    style.text_styles = [
        (TextStyle::Small, FontId::new(12.0, Proportional)),
        (TextStyle::Body, FontId::new(14.5, Proportional)),
        (TextStyle::Button, FontId::new(14.5, Proportional)),
        (TextStyle::Heading, FontId::new(17.0, Proportional)),
        (TextStyle::Monospace, FontId::new(12.5, Monospace)),
    ]
    .into();

    style.animation_time = 0.14;
    // Text that can be selected like in an editor feels out of place here.
    style.interaction.selectable_labels = false;

    // egui's default spacing is tight. More space reads calmer.
    let spacing = &mut style.spacing;
    spacing.item_spacing = vec2(8.0, 6.0);
    spacing.button_padding = vec2(10.0, 5.0);
    spacing.interact_size = vec2(28.0, 26.0);
    spacing.scroll = ScrollStyle::floating();
    // Tooltips use the menu margin, and the window fill and stroke.
    spacing.menu_margin = Margin::same(6);

    let visuals = &mut style.visuals;
    *visuals = Visuals::dark();
    // Softer text edges. egui's dark default makes text look harsh on
    // low-DPI screens.
    visuals.text_options.color_transfer_function = FontColorTransferFunction::Gamma(0.8);
    // The panels' grey, but opaque. Tooltips are not frosted, so a bright
    // HDR highlight behind one would otherwise outshine its text.
    visuals.window_fill = Color32::from_rgb(29, 29, 29);
    visuals.window_stroke = Stroke::new(1.0, HAIRLINE);
    visuals.menu_corner_radius = CornerRadius::same(10);
    visuals.popup_shadow = Shadow {
        offset: [0, 6],
        blur: 18,
        spread: 0,
        color: Color32::from_black_alpha(90),
    };
    // The background of the sidebar's scroll bar.
    visuals.extreme_bg_color = Color32::from_black_alpha(90);
    // The Info button when it is on, and its text.
    visuals.selection.bg_fill = ACCENT;
    visuals.selection.stroke = Stroke::new(1.0, TEXT_VALUE);

    // Widgets have no border and only change their fill on hover. Zero
    // `expansion` stops egui's default growth by 1 px on hover, which looks
    // jumpy.
    let radius = CornerRadius::same(RADIUS_WIDGET);
    let widgets = &mut visuals.widgets;
    widgets.noninteractive = widget(
        Color32::TRANSPARENT,
        Stroke::new(1.0, HAIRLINE),
        TEXT_LABEL,
        radius,
    );
    widgets.inactive = widget(
        Color32::from_white_alpha(14),
        Stroke::NONE,
        TEXT_VALUE,
        radius,
    );
    widgets.hovered = widget(
        Color32::from_white_alpha(26),
        Stroke::NONE,
        TEXT_VALUE,
        radius,
    );
    widgets.active = widget(
        Color32::from_white_alpha(38),
        Stroke::NONE,
        TEXT_VALUE,
        radius,
    );
    widgets.open = widgets.hovered;
}

fn widget(
    fill: Color32,
    bg_stroke: Stroke,
    fg: Color32,
    corner_radius: CornerRadius,
) -> WidgetVisuals {
    WidgetVisuals {
        bg_fill: fill,
        weak_bg_fill: fill,
        bg_stroke,
        corner_radius,
        fg_stroke: Stroke::new(1.0, fg),
        expansion: 0.0,
    }
}

/// Frame for the frosted panels, the sidebar, the toolbar and the toast.
pub fn panel_frame() -> Frame {
    Frame::new()
        .fill(PANEL)
        .stroke(Stroke::new(1.0, HAIRLINE))
        .corner_radius(CornerRadius::same(RADIUS_PANEL))
        .shadow(Shadow {
            offset: [0, 10],
            blur: 32,
            spread: 0,
            color: Color32::from_black_alpha(110),
        })
        .inner_margin(Margin::same(14))
}

/// A section title in the info sidebar: an icon in the label color, then
/// the title in semibold.
pub fn section_title(ui: &mut Ui, icon: &str, title: &str) -> Response {
    // One label with two fonts keeps the line as tall as the title's text.
    // Both parts are centered on the line, which puts the icon's middle on
    // the middle of the title's capitals.
    let mut job = LayoutJob::default();
    job.append(
        icon,
        0.0,
        TextFormat {
            font_id: FontId::new(SECTION_ICON_SIZE, icons::bold::family()),
            color: TEXT_LABEL,
            valign: Align::Center,
            ..TextFormat::default()
        },
    );
    job.append(
        title,
        8.0,
        TextFormat {
            font_id: TextStyle::Body.resolve(ui.style()),
            color: TEXT_VALUE,
            coords: VariationCoords::new([("wght", 600.0)]),
            valign: Align::Center,
            ..TextFormat::default()
        },
    );
    ui.label(job)
}

/// A label/value row in the info sidebar. Long values wrap beside the label.
pub fn row(ui: &mut Ui, label: &str, value: &str) {
    ui.horizontal_top(|ui| {
        ui.vertical(|ui| {
            ui.set_width(LABEL_WIDTH);
            ui.add(Label::new(RichText::new(label).color(TEXT_LABEL)).wrap());
        });
        ui.add(Label::new(RichText::new(value).color(TEXT_VALUE)).wrap());
    });
}

/// A full-width hairline between groups. It is an egui separator like the
/// ones in the toolbar, so both are drawn the same way, in `HAIRLINE`.
pub fn separator(ui: &mut Ui) -> Response {
    ui.add(Separator::default().horizontal().spacing(1.0))
}

/// How a badge is drawn.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BadgeStyle {
    /// Filled with the accent color.
    Filled,
    /// Only an outline.
    Outline,
    /// Filled with amber.
    Warning,
}

/// A small rounded tag such as "HDR". It takes the height of a line of body
/// text, so text beside it lines up with its middle.
pub fn badge(ui: &mut Ui, text: &str, style: BadgeStyle) -> Response {
    const PADDING: f32 = 6.0;
    let (fill, stroke, text_color) = match style {
        BadgeStyle::Filled => (ACCENT, Stroke::NONE, TEXT_VALUE),
        BadgeStyle::Outline => (
            Color32::TRANSPARENT,
            Stroke::new(1.0, TEXT_LABEL),
            TEXT_LABEL,
        ),
        BadgeStyle::Warning => (WARNING, Stroke::NONE, WARNING_TEXT),
    };
    let galley = ui.painter().layout_no_wrap(
        text.to_owned(),
        TextStyle::Small.resolve(ui.style()),
        text_color,
    );
    let line_height = ui.text_style_height(&TextStyle::Body);
    let (rect, response) = ui.allocate_exact_size(
        vec2(galley.size().x + 2.0 * PADDING, line_height),
        Sense::hover(),
    );
    let tag = Rect::from_center_size(rect.center(), vec2(rect.width(), galley.size().y + 2.0));
    let painter = ui.painter();
    painter.rect(tag, CornerRadius::same(4), fill, stroke, StrokeKind::Inside);
    painter.galley(tag.center() - galley.size() / 2.0, galley, text_color);
    response
}

/// A slider with a filled knob, as wide as the available space. The accent
/// fill runs from `origin` to the value, so for exposure it starts at 0 and
/// grows to either side. The value follows the pointer while the button is
/// down and moves in steps of `step`.
pub fn slider(
    ui: &mut Ui,
    value: &mut f32,
    range: RangeInclusive<f32>,
    origin: f32,
    step: f32,
) -> Response {
    const KNOB_RADIUS: f32 = 8.0;
    const RAIL_HEIGHT: f32 = 4.0;
    let (min, max) = (*range.start(), *range.end());
    // Just tall enough for the knob and its shadow, so no empty space
    // shows above and below it.
    let (rect, mut response) = ui.allocate_exact_size(
        vec2(ui.available_width(), 2.0 * KNOB_RADIUS + 4.0),
        Sense::click_and_drag(),
    );
    // The rail ends one knob radius inside the widget, so the knob at either
    // end stays inside it too.
    let rail = Rangef::new(rect.left() + KNOB_RADIUS, rect.right() - KNOB_RADIUS);
    let x_at = |value: f32| rail.min + rail.span() * (value.clamp(min, max) - min) / (max - min);

    // A tap can press and release within one pass. The button is then no
    // longer down, but egui still knows where the click was. Its own slider
    // reads that too. Only the primary button moves the knob.
    let held = response.is_pointer_button_down_on() && ui.input(|i| i.pointer.primary_down());
    if (held || response.clicked())
        && let Some(pointer) = response.interact_pointer_pos()
    {
        let fraction = ((pointer.x - rail.min) / rail.span()).clamp(0.0, 1.0);
        let new_value = ((min + fraction * (max - min)) / step).round() * step;
        if new_value.to_bits() != value.to_bits() {
            *value = new_value;
            response.mark_changed();
        }
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let middle = rect.center().y;
        let bar = |from: f32, to: f32| {
            Rect::from_x_y_ranges(
                from.min(to)..=from.max(to),
                middle - RAIL_HEIGHT / 2.0..=middle + RAIL_HEIGHT / 2.0,
            )
        };
        let radius = CornerRadius::same(2);
        painter.rect_filled(
            bar(rail.min, rail.max),
            radius,
            Color32::from_white_alpha(40),
        );
        let (origin_x, value_x) = (x_at(origin), x_at(*value));
        painter.rect_filled(bar(origin_x, value_x), radius, ACCENT);
        // A short mark shows where the origin is.
        painter.line_segment(
            [pos2(origin_x, middle - 6.0), pos2(origin_x, middle + 6.0)],
            Stroke::new(1.0, Color32::from_white_alpha(90)),
        );
        // A soft shadow below the knob lifts it off the rail.
        painter.circle_filled(
            pos2(value_x, middle + 1.0),
            KNOB_RADIUS + 1.0,
            Color32::from_black_alpha(70),
        );
        let knob = if response.hovered() || response.dragged() {
            TEXT_VALUE
        } else {
            TEXT_LABEL
        };
        painter.circle_filled(pos2(value_x, middle), KNOB_RADIUS, knob);
    }
    // The same open and closed hand as when panning the image.
    let cursor = if response.dragged() {
        CursorIcon::Grabbing
    } else {
        CursorIcon::Grab
    };
    response.on_hover_and_drag_cursor(cursor)
}

/// The recessed background of the segmented control and the histogram.
pub fn well(painter: &Painter, rect: Rect) {
    painter.rect_filled(
        rect,
        CornerRadius::same(RADIUS_WIDGET + 1),
        Color32::from_black_alpha(70),
    );
}

/// A row of options like the segmented control on macOS, as wide as the
/// available space. A pill slides to the selected option. Used for the
/// background choice.
pub fn segmented<T: PartialEq + Copy>(
    ui: &mut Ui,
    value: &mut T,
    options: &[(T, &str)],
) -> Response {
    const INSET: f32 = 2.0;

    let font = TextStyle::Button.resolve(ui.style());
    let height = ui.spacing().interact_size.y;
    let galleys: Vec<_> = options
        .iter()
        .map(|(_, label)| {
            ui.painter()
                .layout_no_wrap((*label).to_owned(), font.clone(), Color32::PLACEHOLDER)
        })
        .collect();
    let (rect, mut response) =
        ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());

    #[expect(clippy::cast_precision_loss)] // A handful of options.
    let segment_width = (rect.width() - 2.0 * INSET) / options.len().max(1) as f32;
    let segments: Vec<Rect> = (0..options.len())
        .map(|index| {
            #[expect(clippy::cast_precision_loss)] // A handful of options.
            let x = rect.left() + INSET + segment_width * index as f32;
            Rect::from_min_size(
                pos2(x, rect.top() + INSET),
                vec2(segment_width, height - 2.0 * INSET),
            )
        })
        .collect();

    // Each segment is its own click target. The whole control only reports
    // a change. It also counts as hovered while a segment is, so that a
    // tooltip on it shows.
    let mut hovered = vec![false; options.len()];
    for (i, seg) in segments.iter().enumerate() {
        let r = ui
            // Not `with(i)`, which egui uses for the control's tooltips.
            .interact(*seg, response.id.with(("segment", i)), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand);
        hovered[i] = r.hovered();
        if r.clicked() && options[i].0 != *value {
            *value = options[i].0;
            response.mark_changed();
        }
        response = response.union(r);
    }

    let selected = options.iter().position(|(v, _)| v == value).unwrap_or(0);
    let target = segments[selected];
    let time = ui.style().animation_time * 1.4;
    // The pill's position is animated relative to the control. So only a new
    // selection slides it, not the control moving with its panel.
    let left = rect.left()
        + ui.ctx().animate_value_with_time(
            response.id.with("pill-left"),
            target.left() - rect.left(),
            time,
        );

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        well(painter, rect);
        for (i, seg) in segments.iter().enumerate() {
            if hovered[i] && i != selected {
                painter.rect_filled(
                    *seg,
                    CornerRadius::same(RADIUS_WIDGET - 1),
                    Color32::from_white_alpha(14),
                );
            }
        }
        // The selected option sits on an accent pill, like the Info button
        // when it is on.
        let pill = Rect::from_min_size(pos2(left, target.top()), target.size());
        painter.rect_filled(pill, CornerRadius::same(RADIUS_WIDGET - 1), ACCENT);
        for (i, (seg, galley)) in segments.iter().zip(galleys).enumerate() {
            let color = if i == selected || hovered[i] {
                TEXT_VALUE
            } else {
                TEXT_LABEL
            };
            painter.galley(seg.center() - galley.size() / 2.0, galley, color);
        }
    }
    response
}

#[cfg(test)]
mod tests {
    use egui::{Event, Modifiers, PointerButton, Pos2, RawInput};

    use super::*;

    #[test]
    fn slider_follows_a_tap_of_the_primary_button() {
        let ctx = Context::default();
        let mut value = 0.0;
        // Runs a pass and returns where the slider is.
        let run = |events: Vec<Event>, value: &mut f32| {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(200.0, 100.0))),
                events,
                ..RawInput::default()
            };
            let mut rail = Rect::NOTHING;
            let mut output = ctx.run_ui(input, |ui| {
                rail = slider(ui, value, -1.0..=1.0, 0.0, 0.05).rect;
            });
            output.textures_delta.clear();
            rail
        };
        // egui finds the widget under the pointer by the last pass.
        let rail = run(Vec::new(), &mut value);
        // A tap presses and releases in the same pass.
        let tap = |button, pos| {
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
                Event::PointerButton {
                    pos,
                    button,
                    pressed: false,
                    modifiers: Modifiers::NONE,
                },
            ]
        };
        let right_end = pos2(rail.right() - 1.0, rail.center().y);
        run(tap(PointerButton::Secondary, right_end), &mut value);
        assert!(value.abs() < f32::EPSILON, "{value}");
        run(tap(PointerButton::Primary, right_end), &mut value);
        assert!((value - 1.0).abs() < f32::EPSILON, "{value}");
    }

    #[test]
    fn panel_grey_matches_the_empty_state_background() {
        let shader = include_str!("../gpu/shaders/presentation.wgsl");
        let (_, after) = shader
            .split_once("const EMPTY_STATE_GREY: f32 = ")
            .expect("the shader declares the empty-state grey");
        let grey: f32 = after.split_once(';').unwrap().0.parse().unwrap();
        let [red, green, blue, _] = PANEL.to_srgba_unmultiplied();
        assert_eq!((red, green), (blue, blue));
        let linear = egui::ecolor::linear_f32_from_gamma_u8(red);
        assert!((linear - grey).abs() < 0.001, "{linear} != {grey}");
    }
}
