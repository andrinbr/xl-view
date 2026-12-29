//! What the UI shows: the info sidebar, the toolbar, the toast and the
//! welcome screen.

use std::time::Duration;

use egui::epaint::{BandPoint, BandShape};
use egui::{
    Align, Align2, Color32, ColorImage, Context, FontId, Id, Image, Label, Layout, Margin, Order,
    Pos2, Rangef, Rect, RichText, ScrollArea, Sense, Separator, Shape, Stroke, TextStyle,
    TextureHandle, TextureOptions, Ui, Vec2, pos2, vec2,
};
use xl_view::color::{HDR_REFERENCE_WHITE_NITS, PQ_PEAK_NITS, SourceIntensityTarget};
use xl_view::decode::{HISTOGRAM_BINS_PER_STOP, HISTOGRAM_REFERENCE_WHITE_BIN, Histogram};

use super::theme::icons::bold as icons;
use super::theme::{self, BadgeStyle};
use super::{InfoRow, InfoSection, InfoSectionKind, Notice, NoticeLevel, Progress};
use crate::APPLICATION_NAME;
use crate::app_icon;
use crate::cli::{BackgroundMode, ToolbarMode};
use crate::gpu::MAX_EXPOSURE_STOPS;

/// Space between the panels and the window's edges.
const MARGIN: f32 = 12.0;
const SIDEBAR_WIDTH: f32 = 390.0;
/// The width the open sidebar takes on the right, with its margins. The
/// toolbar stays left of it, so the two never overlap.
const SIDEBAR_SPACE: f32 = SIDEBAR_WIDTH + 2.0 * MARGIN;
/// The toolbar takes this share of the window's width, up to
/// `TOOLBAR_MAX_WIDTH`. Its width never depends on the file name, so its
/// buttons stay under the pointer while browsing.
const TOOLBAR_WIDTH_SHARE: f32 = 0.5;
/// Below this, the file name would have little room on narrow windows.
const TOOLBAR_MIN_WIDTH: f32 = 400.0;
const TOOLBAR_MAX_WIDTH: f32 = 640.0;
/// The icons on the toolbar's buttons.
const TOOLBAR_ICON_SIZE: f32 = 17.0;
/// An icon's line is only as tall as the icon, so the buttons are set
/// taller, to make the bar `TOOLBAR_HEIGHT` tall.
const TOOLBAR_BUTTON_HEIGHT: f32 = 31.0;
/// The toast keeps this far above the bottom margin, clear of the toolbar
/// even while the toolbar hides. A test checks it against the drawn bar.
const TOOLBAR_HEIGHT: f32 = 45.0;
/// Between the toast and the toolbar.
const TOAST_GAP: f32 = 8.0;
/// How long a toast shows, with its fades.
const INFO_TOAST_TIME: Duration = Duration::from_secs(2);
const ERROR_TOAST_TIME: Duration = Duration::from_secs(6);
/// Progress shows only after this long, when it starts to look stuck.
const PROGRESS_DELAY: Duration = Duration::from_secs(3);
/// How long the toolbar and a toast take to fade in, and again to fade out.
const FADE: Duration = Duration::from_millis(250);
/// How far the frosted panels blur the image behind them, in points.
pub const BLUR_RADIUS: f32 = 24.0;
/// The histogram's well, without its row of stop labels.
const HISTOGRAM_HEIGHT: f32 = 62.0;
/// The toolbar hides when the pointer rests this long.
const CHROME_IDLE: Duration = Duration::from_secs(2);
/// The exposure slider moves in steps of a twentieth of a stop. The keys
/// move in quarter stops, which the slider can show exactly.
const EXPOSURE_STEP: f32 = 0.05;
const LOGO_SIZE: f32 = 152.0;
const WELCOME_HELP: &str = "or drag and drop a file here";
// Area ids.
const SIDEBAR: &str = "info-sidebar";
const TOOLBAR: &str = "toolbar";
const TOAST: &str = "toast";
const WELCOME: &str = "welcome";

const BACKGROUNDS: [(BackgroundMode, &str); 4] = [
    (BackgroundMode::Black, "Black"),
    (BackgroundMode::MiddleGray, "Grey"),
    (BackgroundMode::White, "White"),
    (BackgroundMode::Checkerboard, "Checker"),
];

pub enum Screen<'a> {
    /// No UI, such as over the diagnostics pattern.
    Blank,
    /// No image yet: the logo, the name and how to open one.
    Welcome,
    Image(ImageView<'a>),
}

pub struct ImageView<'a> {
    pub file_name: &'a str,
    /// One-based index and count of the images in the folder.
    pub position: Option<(usize, usize)>,
    pub info_visible: bool,
    pub sections: &'a [InfoSection],
    pub status: OutputStatusLine<'a>,
    pub exposure_stops: f32,
    pub background: BackgroundMode,
    pub toolbar: ToolbarMode,
}

/// What the display shows, at the top of the sidebar: an HDR or SDR badge
/// and a detail. It describes the output, not the image.
pub struct OutputStatusLine<'a> {
    pub hdr_output: bool,
    /// Beside the badge: the peak, or why HDR is off.
    pub detail: &'a str,
    /// Problems, shown in amber below. They also turn the badge amber.
    pub warnings: &'a [&'a str],
}

/// A notice and how long it has been on screen.
pub struct Toast<'a> {
    pub notice: &'a Notice,
    pub age: Duration,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    Open,
    Previous,
    Next,
    SetExposure(f32),
    SetBackground(BackgroundMode),
    ToggleInfo,
    ToggleToolbarPin,
}

/// A panel, in points, that the presentation shader frosts the image behind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Panel {
    pub rect: Rect,
    pub corner_radius: f32,
    /// Follows the panel's fade, so the blur fades with it.
    pub opacity: f32,
}

#[derive(Debug, Default)]
pub struct ViewOutput {
    pub actions: Vec<Action>,
    pub panels: Vec<Panel>,
}

pub fn show(
    ctx: &Context,
    screen: &Screen<'_>,
    toast: Option<&Toast<'_>>,
    progress: Option<&Progress>,
) -> ViewOutput {
    let mut out = ViewOutput::default();
    let mut info_visible = false;
    match screen {
        Screen::Blank => {}
        Screen::Welcome => welcome(ctx, &mut out.actions),
        Screen::Image(view) => {
            // The sidebar stays until it is toggled off. Only the toolbar hides.
            if view.info_visible {
                out.panels.push(sidebar(ctx, view, &mut out.actions));
            }
            out.panels.extend(toolbar(ctx, view, &mut out.actions));
            info_visible = view.info_visible;
        }
    }
    // On every screen, so an image that fails to open before any other is
    // shown still reports it.
    let panel = toast
        .and_then(|toast| show_notice(ctx, toast, info_visible))
        .or_else(|| show_progress(ctx, progress?, toast, info_visible));
    out.panels.extend(panel);
    out
}

/// egui places an area by its size in the last pass. A new area has no
/// size yet, so egui lays it out unseen first. When the size changed, this
/// runs the pass again at once. The area then shows in this pass, at its
/// real size and place, instead of after the next input.
fn redo_pass_if_resized(ctx: &Context, area: &egui::Response) {
    let id = area.id.with("size");
    let size = area.rect.size();
    if ctx.data(|data| data.get_temp::<Vec2>(id)) != Some(size) {
        ctx.data_mut(|data| data.insert_temp(id, size));
        ctx.request_discard("an area changed size");
    }
}

fn sidebar(ctx: &Context, view: &ImageView<'_>, actions: &mut Vec<Action>) -> Panel {
    let frame = theme::panel_frame();
    let margin = frame.total_margin();
    // The frame adds its margins around this, which makes the panel exactly
    // SIDEBAR_WIDTH wide and as tall as the window minus the margins.
    let inner = vec2(
        SIDEBAR_WIDTH - margin.sum().x,
        (ctx.content_rect().height() - 2.0 * MARGIN - margin.sum().y).max(0.0),
    );
    let area = egui::Area::new(Id::unique(SIDEBAR))
        .anchor(Align2::RIGHT_TOP, vec2(-MARGIN, MARGIN))
        .constrain(false)
        // Show it at once, like the blur behind it.
        .fade_in(false)
        .show(ctx, |ui| {
            frame.show(ui, |ui| {
                ui.set_width(inner.x);
                ui.set_height(inner.y);
                // The sidebar's lines sit closer than the theme's spacing.
                ui.spacing_mut().item_spacing.y = 4.0;
                sidebar_header(ui, view, actions);
                ui.add_space(12.0);
                theme::separator(ui);
                ui.add_space(4.0);
                // The footer is laid out first, from the bottom up. The image
                // details then scroll in the space between the header and the
                // footer, which both stay put.
                ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                    sidebar_footer(ui);
                    ui.add_space(8.0);
                    theme::separator(ui);
                    ui.add_space(4.0);
                    ui.with_layout(Layout::top_down(Align::Min), |ui| {
                        // By default egui keeps it at least 64 points tall, which
                        // would reach over the footer in a short window.
                        ScrollArea::vertical()
                            .auto_shrink([false; 2])
                            .min_scrolled_height(0.0)
                            .show(ui, |ui| info_sections(ui, view.sections));
                    });
                });
            });
        });
    redo_pass_if_resized(ctx, &area.response);
    Panel {
        rect: area.response.rect,
        corner_radius: theme::PANEL_CORNER_RADIUS,
        opacity: 1.0,
    }
}

/// The part of the sidebar that never scrolls: the output status and the
/// view controls.
fn sidebar_header(ui: &mut Ui, view: &ImageView<'_>, actions: &mut Vec<Action>) {
    // The title makes clear that HDR here means the display's output. An
    // SDR image on an HDR display still shows HDR.
    theme::section_title(ui, icons::MONITOR, "Display");
    ui.add_space(2.0);
    status_line(ui, &view.status);
    ui.add_space(14.0);

    ui.horizontal(|ui| {
        ui.label(RichText::new("Exposure").color(theme::TEXT_LABEL));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new(exposure_label(view.exposure_stops)).color(theme::TEXT_VALUE));
        });
    });
    let mut exposure = view.exposure_stops;
    let slider = theme::slider(
        ui,
        &mut exposure,
        -MAX_EXPOSURE_STOPS..=MAX_EXPOSURE_STOPS,
        0.0,
        EXPOSURE_STEP,
    )
    .on_hover_text("Exposure ([ and ])\nDouble-click to reset");
    if slider.double_clicked() {
        actions.push(Action::SetExposure(0.0));
    } else if slider.changed() {
        actions.push(Action::SetExposure(exposure));
    }
    ui.add_space(10.0);

    ui.label(RichText::new("Background").color(theme::TEXT_LABEL));
    let mut background = view.background;
    if theme::segmented(ui, &mut background, &BACKGROUNDS)
        .on_hover_text("Background (B)")
        .changed()
    {
        actions.push(Action::SetBackground(background));
    }
}

/// The app's name on the left and its version on the right, in small text.
fn sidebar_footer(ui: &mut Ui) {
    let font = TextStyle::Small.resolve(ui.style());
    let name = ui.label(
        RichText::new(APPLICATION_NAME)
            .font(font.clone())
            .color(theme::TEXT_LABEL),
    );
    // The version is painted on the name's line, so the footer is as tall as
    // the text. `ui.horizontal` would make the line as tall as a button.
    ui.painter().text(
        pos2(ui.max_rect().right(), name.rect.center().y),
        Align2::RIGHT_CENTER,
        concat!("v", env!("CARGO_PKG_VERSION")),
        font,
        theme::TEXT_LABEL,
    );
}

fn status_line(ui: &mut Ui, status: &OutputStatusLine<'_>) {
    let style = if !status.warnings.is_empty() {
        BadgeStyle::Warning
    } else if status.hdr_output {
        BadgeStyle::Filled
    } else {
        BadgeStyle::Outline
    };
    let mut text_start = 0.0;
    ui.horizontal_top(|ui| {
        let badge = theme::badge(ui, if status.hdr_output { "HDR" } else { "SDR" }, style);
        text_start = badge.rect.width() + ui.spacing().item_spacing.x;
        ui.add(Label::new(RichText::new(status.detail).color(theme::TEXT_VALUE)).wrap());
    });
    // Warnings start where the detail starts, below it.
    for warning in status.warnings {
        ui.horizontal_top(|ui| {
            ui.add_space(text_start);
            ui.add(Label::new(RichText::new(*warning).small().color(theme::WARNING)).wrap());
        });
    }
}

/// "+0.7 EV", "-1.25 EV" or "0 EV".
fn exposure_label(stops: f32) -> String {
    if stops.abs() < 0.005 {
        return "0 EV".to_owned();
    }
    let value = format!("{stops:+.2}");
    format!("{} EV", value.trim_end_matches('0').trim_end_matches('.'))
}

fn info_sections(ui: &mut Ui, sections: &[InfoSection]) {
    for (index, section) in sections
        .iter()
        .filter(|section| !section.rows.is_empty())
        .enumerate()
    {
        if index == 0 {
            ui.add_space(4.0);
        } else {
            // With the item spacing above and below it, the hairline leaves
            // the 18 points between sections that they had without it.
            ui.add(Separator::default().horizontal().spacing(10.0));
        }
        let (icon, title) = section_heading(section.kind);
        theme::section_title(ui, icon, title);
        ui.add_space(2.0);
        for row in &section.rows {
            match row {
                InfoRow::Text(label, value) => theme::row(ui, label, value),
                InfoRow::Histogram {
                    bins,
                    intensity_target,
                } => {
                    ui.add_space(6.0);
                    histogram(ui, bins, *intensity_target);
                    ui.add_space(2.0);
                }
            }
        }
    }
    ui.add_space(4.0);
}

/// The icon and title of an info section.
fn section_heading(kind: InfoSectionKind) -> (&'static str, &'static str) {
    match kind {
        InfoSectionKind::Image => (icons::IMAGE, "Image"),
        InfoSectionKind::Source => (icons::CHART_BAR, "Source"),
        InfoSectionKind::Capture => (icons::CAMERA, "Capture"),
        InfoSectionKind::Location => (icons::MAP_PIN, "Location"),
        InfoSectionKind::Attribution => (icons::USER, "Attribution"),
    }
}

/// A smoothed curve on a log axis from black to the PQ peak, in a well like
/// the segmented control's. The curve is white up to SDR white and in the
/// accent above it. Dashed lines mark SDR white and each stop above it, with
/// ticks and labels below the curve's baseline. A solid accent line marks the
/// declared peak.
#[expect(clippy::cast_precision_loss)] // A few hundred bins and pixels.
fn histogram(ui: &mut Ui, bins: &Histogram, target: Option<SourceIntensityTarget>) {
    let label_height = ui.text_style_height(&TextStyle::Small);
    let (rect, _) = ui.allocate_exact_size(
        vec2(ui.available_width(), HISTOGRAM_HEIGHT + label_height),
        Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    theme::well(&painter, rect);
    // This far in, the curve's corners stay inside the well's rounded ones.
    // The labels take a row below it.
    let plot = rect
        .shrink(6.0)
        .with_max_y(rect.bottom() - 6.0 - label_height);
    let end = axis_position(f64::from(PQ_PEAK_NITS));
    let x_at = |bin: f32| plot.left() + plot.width() * (bin / end).clamp(0.0, 1.0);
    // The lines go first, so the curve covers them. Each gets a tick below
    // the baseline with its label hanging from it, "SDR" at SDR white and
    // then the stops above it.
    let marks = Stroke::new(1.0, Color32::from_white_alpha(46));
    painter.hline(plot.x_range(), plot.bottom(), marks);
    let font = TextStyle::Small.resolve(ui.style());
    let tick_end = plot.bottom() + 3.0;
    let stops = (HISTOGRAM_REFERENCE_WHITE_BIN..bins.len()).step_by(HISTOGRAM_BINS_PER_STOP);
    for (stop, bin) in stops.enumerate() {
        let x = x_at(bin as f32);
        painter.extend(Shape::dashed_line(
            &[pos2(x, plot.top()), pos2(x, plot.bottom())],
            marks,
            3.0,
            3.0,
        ));
        painter.vline(x, plot.bottom()..=tick_end, marks);
        let label = if stop == 0 {
            "SDR".to_owned()
        } else {
            format!("+{stop}")
        };
        painter.text(
            pos2(x, tick_end),
            Align2::CENTER_TOP,
            label,
            font.clone(),
            theme::TEXT_LABEL,
        );
    }
    let curve = curve_points(bins, plot, x_at);
    if !curve.is_empty() {
        // The whole curve is drawn twice, clipped to either side of SDR white.
        // Its color then changes exactly at the line there.
        let (sdr, hdr) = rect.split_left_right_at_x(x_at(HISTOGRAM_REFERENCE_WHITE_BIN as f32));
        // The white line is softened. The accent's stays opaque, because the
        // dark accent is faint on the well.
        let (below, above) = bins.split_at(HISTOGRAM_REFERENCE_WHITE_BIN);
        let passes = [
            (sdr, below, Color32::WHITE, 0.75),
            (hdr, above, theme::ACCENT, 1.0),
        ];
        for (clip, side_bins, color, line_opacity) in passes {
            // A side without content of its own is skipped. Its line would
            // still reach a little past SDR white where the curve meets the
            // baseline there.
            if side_bins.iter().all(|count| *count == 0) {
                continue;
            }
            let painter = painter.with_clip_rect(clip);
            // egui fills only convex polygons. A band from the curve down to
            // the baseline can take any shape.
            let band = curve
                .iter()
                .map(|point| BandPoint::new(point.x, point.y..=plot.bottom()))
                .collect();
            painter.add(BandShape::filled(band, color.gamma_multiply(0.2)));
            painter.line(
                curve.clone(),
                Stroke::new(1.25, color.gamma_multiply(line_opacity)),
            );
        }
    }
    if let Some(target) = target {
        // The line stands at the upper edge of the target's bin, where the
        // curve of content up to the target ends. At the end of the axis it
        // moves half a point in, to stay inside the plot.
        let x = x_at(axis_position(target.nits()).ceil()).min(plot.right() - 0.5);
        painter.line_segment(
            [pos2(x, plot.top()), pos2(x, plot.bottom())],
            Stroke::new(1.0, theme::ACCENT),
        );
    }
}

/// The histogram's curve in `plot`. It has a point in the middle of each bin
/// from the first that is not empty to the last, and a point on the baseline
/// at either end. Heights follow the square root of the count, which keeps
/// small bins visible, averaged with the neighboring bins. The tallest point
/// reaches the top of the plot. A bin that is not empty is at least one point
/// tall, and an empty bin stays empty, so an SDR image shows nothing above
/// SDR white. No pixels give no points.
#[expect(clippy::cast_precision_loss)] // A few hundred bins and pixels.
fn curve_points(bins: &Histogram, plot: Rect, x_at: impl Fn(f32) -> f32) -> Vec<Pos2> {
    let (Some(first), Some(last)) = (
        bins.iter().position(|count| *count > 0),
        bins.iter().rposition(|count| *count > 0),
    ) else {
        return Vec::new();
    };
    let largest = bins.iter().copied().max().unwrap_or(1) as f32;
    let roots = bins.map(|count| (count as f32 / largest).sqrt());
    let smoothed: Vec<f32> = bins
        .iter()
        .enumerate()
        .map(|(bin, count)| {
            if *count == 0 {
                return 0.0;
            }
            let before = roots[bin.saturating_sub(1)];
            let after = roots[(bin + 1).min(roots.len() - 1)];
            (before + 2.0 * roots[bin] + after) / 4.0
        })
        .collect();
    let tallest = smoothed.iter().copied().fold(0.0, f32::max);
    let mut points = vec![pos2(x_at(first as f32), plot.bottom())];
    for (bin, height) in smoothed.iter().enumerate().take(last + 1).skip(first) {
        let height = if *height > 0.0 {
            (height / tallest * plot.height()).max(1.0)
        } else {
            0.0
        };
        points.push(pos2(x_at(bin as f32 + 0.5), plot.bottom() - height));
    }
    points.push(pos2(x_at((last + 1) as f32), plot.bottom()));
    points
}

/// Where a luminance lies on the histogram's axis, in bins.
#[expect(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // An axis of 125 bins.
fn axis_position(nits: f64) -> f32 {
    let stops = (nits / f64::from(HDR_REFERENCE_WHITE_NITS)).log2() as f32;
    HISTOGRAM_REFERENCE_WHITE_BIN as f32 + HISTOGRAM_BINS_PER_STOP as f32 * stops
}

/// The bottom bar: previous, position, next, file name, the Info toggle and
/// the pin. Unless pinned or hidden, it hides while the pointer rests.
fn toolbar(ctx: &Context, view: &ImageView<'_>, actions: &mut Vec<Action>) -> Option<Panel> {
    let id = Id::unique(TOOLBAR);
    // Every mode shares one fade, so switching modes fades the bar too.
    let shown = match view.toolbar {
        ToolbarMode::Auto => pointer_active(ctx),
        ToolbarMode::Pinned => true,
        ToolbarMode::Hidden => false,
    };
    let opacity = ctx.animate_bool_with_time(id.with("fade"), shown, FADE.as_secs_f32());
    if opacity <= 0.0 {
        return None;
    }
    let span = toolbar_span(ctx, view.info_visible);
    let frame = theme::panel_frame().inner_margin(Margin::symmetric(8, 6));
    let bar = egui::Area::new(id)
        // In front of the sidebar where a narrow window makes them overlap.
        // A newly opened sidebar would otherwise come to the front.
        .order(Order::Foreground)
        .anchor(
            Align2::LEFT_BOTTOM,
            vec2(span.min - ctx.content_rect().left(), -MARGIN),
        )
        // The chrome opacity already fades it in and out.
        .fade_in(false)
        .show(ctx, |ui| {
            ui.multiply_opacity(opacity);
            frame.show(ui, |ui| {
                ui.set_width((span.span() - frame.total_margin().sum().x).max(0.0));
                ui.horizontal(|ui| toolbar_contents(ui, view, actions));
            });
        });
    // A new bar is laid out unseen first. This shows it in the same pass.
    redo_pass_if_resized(ctx, &bar.response);
    Some(Panel {
        rect: bar.response.rect,
        corner_radius: theme::PANEL_CORNER_RADIUS,
        opacity,
    })
}

/// Whether the toolbar shows in auto mode: while the pointer moves or rests
/// on the UI, and until it has rested for `CHROME_IDLE`.
fn pointer_active(ctx: &Context) -> bool {
    let since_move = ctx.input(|i| i.pointer.time_since_last_movement());
    let over_ui = ctx.is_pointer_over_egui();
    let moving = since_move < CHROME_IDLE.as_secs_f32();
    if moving && !over_ui {
        // Run again when it is time to start fading. Resting on the UI needs
        // no timer, because leaving it is a pointer movement.
        ctx.request_repaint_after(Duration::from_secs_f32(
            CHROME_IDLE.as_secs_f32() - since_move,
        ));
    }
    moving || over_ui
}

/// Where the toolbar lies across the window, in points. The toast lines up
/// with it.
fn toolbar_span(ctx: &Context, info_visible: bool) -> Rangef {
    let window = ctx.content_rect();
    // The space left of the sidebar, or the whole window without it.
    let free = Rangef::new(
        window.left() + MARGIN,
        window.right() - if info_visible { SIDEBAR_SPACE } else { MARGIN },
    );
    let width = (window.width() * TOOLBAR_WIDTH_SHARE)
        .clamp(TOOLBAR_MIN_WIDTH, TOOLBAR_MAX_WIDTH)
        .min(free.span())
        .max(0.0);
    // Centered on the window, so opening the sidebar leaves the bar in
    // place. It moves left only where it would reach under the sidebar.
    // In a window too narrow for the sidebar, the bar's left edge still
    // stays on screen.
    let left = (window.center().x - width / 2.0)
        .min(free.max - width)
        .max(free.min);
    Rangef::new(left, left + width)
}

fn toolbar_contents(ui: &mut Ui, view: &ImageView<'_>, actions: &mut Vec<Action>) {
    // The arrows stay enabled at either end of the folder. The position is
    // looked up once per image, but each click lists the folder again like
    // the arrow keys do, so it finds images added since.
    let height = ui.spacing().interact_size.y;
    let icon_button = |icon| {
        egui::Button::new(icons::rich(icon).size(TOOLBAR_ICON_SIZE))
            .min_size(vec2(0.0, TOOLBAR_BUTTON_HEIGHT))
    };
    let previous = ui
        .add(icon_button(icons::CARET_LEFT))
        .on_hover_text("Previous image (←)");
    if previous.clicked() {
        actions.push(Action::Previous);
    }
    let position = view
        .position
        .map_or_else(String::new, |(index, count)| format!("{index} / {count}"));
    ui.add_sized(
        vec2(position_width(ui, view.position), height),
        Label::new(RichText::new(position).color(theme::TEXT_VALUE)),
    );
    if ui
        .add(icon_button(icons::CARET_RIGHT))
        .on_hover_text("Next image (→)")
        .clicked()
    {
        actions.push(Action::Next);
    }
    let separator = ui.separator().rect.width();
    // The name is centered in the width that is left after the separator,
    // the Info button and the pin that follow it. A longer name ends in "…"
    // and shows in full on hover. These widths are measured by hand. A
    // layout from the right edge would squeeze the items over each other in
    // a window too narrow for the bar, where the bar should grow instead.
    let button_width = |icon: &str| {
        ui.painter()
            .layout_no_wrap(
                icon.to_owned(),
                FontId::new(TOOLBAR_ICON_SIZE, icons::family()),
                Color32::WHITE,
            )
            .size()
            .x
            + 2.0 * ui.spacing().button_padding.x
    };
    let buttons = button_width(icons::INFO) + button_width(icons::PUSH_PIN_SIMPLE);
    let after_name = 3.0 * ui.spacing().item_spacing.x + separator + buttons;
    let name_width = (ui.available_width() - after_name).max(0.0);
    ui.add_sized(
        vec2(name_width, height),
        Label::new(RichText::new(view.file_name).color(theme::TEXT_VALUE)).truncate(),
    );
    ui.separator();
    // Filled with the accent color while the sidebar is open.
    let info = icon_button(icons::INFO).selected(view.info_visible);
    if ui.add(info).on_hover_text("Image info (I)").clicked() {
        actions.push(Action::ToggleInfo);
    }
    let pinned = view.toolbar == ToolbarMode::Pinned;
    let pin = icon_button(icons::PUSH_PIN_SIMPLE).selected(pinned);
    let hint = if pinned {
        "Unpin toolbar (T)"
    } else {
        "Pin toolbar (T)"
    };
    if ui.add(pin).on_hover_text(hint).clicked() {
        actions.push(Action::ToggleToolbarPin);
    }
}

/// The width for "3 / 12" that fits every position in the folder, so it
/// stays the same while browsing. Digits can differ in width, so it measures
/// the widest ones. Before the position is known it fits two digits.
fn position_width(ui: &Ui, position: Option<(usize, usize)>) -> f32 {
    let digits = position.map_or(2, |(_, count)| count.to_string().len());
    let font = TextStyle::Body.resolve(ui.style());
    ["0", "8"]
        .into_iter()
        .map(|digit| {
            let number = digit.repeat(digits);
            ui.painter()
                .layout_no_wrap(format!("{number} / {number}"), font.clone(), Color32::WHITE)
                .size()
                .x
        })
        .fold(0.0, f32::max)
}

/// A notice above the toolbar, in the same place whether the toolbar shows
/// or not. It fades in, holds and fades out. Clicks pass through it to the
/// image.
fn show_notice(ctx: &Context, toast: &Toast<'_>, info_visible: bool) -> Option<Panel> {
    let time = toast_time(toast.notice.level);
    if toast.age >= time {
        return None;
    }
    // The fades need a pass for every frame. While the toast holds, no pass
    // is needed until the fade out starts.
    let fade_out = time.saturating_sub(FADE);
    if toast.age < FADE || toast.age >= fade_out {
        ctx.request_repaint();
    } else {
        ctx.request_repaint_after(fade_out.saturating_sub(toast.age));
    }
    let opacity = toast_opacity(toast.age, time);
    let is_error = toast.notice.level == NoticeLevel::Error;
    let text = &toast.notice.text;
    Some(draw_toast(ctx, text, is_error, opacity, info_visible))
}

/// An ongoing operation, after a delay and once `toast` has expired. It fades
/// in and stays until completion.
fn show_progress(
    ctx: &Context,
    progress: &Progress,
    toast: Option<&Toast<'_>>,
    info_visible: bool,
) -> Option<Panel> {
    let Some(mut age) = progress.age.checked_sub(PROGRESS_DELAY) else {
        ctx.request_repaint_after(PROGRESS_DELAY.saturating_sub(progress.age));
        return None;
    };
    // After a toast it fades in again, because it was not visible until then.
    if let Some(toast) = toast {
        let since_expiry = toast.age.saturating_sub(toast_time(toast.notice.level));
        age = age.min(since_expiry);
    }
    if age < FADE {
        ctx.request_repaint();
    }
    let opacity = (age.as_secs_f32() / FADE.as_secs_f32()).min(1.0);
    let text = &progress.text;
    Some(draw_toast(ctx, text, false, opacity, info_visible))
}

fn draw_toast(
    ctx: &Context,
    text: &str,
    is_error: bool,
    opacity: f32,
    info_visible: bool,
) -> Panel {
    let span = toolbar_span(ctx, info_visible);
    let window = ctx.content_rect();
    // Beside the sidebar of a narrow window, the toolbar's room is too
    // narrow for wrapped text to read well. There the toast may be as wide
    // as the toolbar's minimum, in front of the sidebar. The constraint
    // below moves it right to keep it in the window.
    let width = span
        .span()
        .max(TOOLBAR_MIN_WIDTH.min(window.width() - 2.0 * MARGIN));
    let frame = theme::panel_frame().inner_margin(Margin::symmetric(12, 8));
    let area = egui::Area::new(Id::unique(TOAST))
        .order(Order::Foreground)
        // The anchor's offset counts from the middle of the window's bottom
        // edge. The toast is centered over the toolbar, which the sidebar
        // can push left of the middle.
        .anchor(
            Align2::CENTER_BOTTOM,
            vec2(
                span.center() - window.center().x,
                -(MARGIN + TOOLBAR_HEIGHT + TOAST_GAP),
            ),
        )
        // Shrunk only across, so the anchor still counts from the bottom
        // edge of the window.
        .constrain_to(window.shrink2(vec2(MARGIN, 0.0)))
        .interactable(false)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.multiply_opacity(opacity);
            frame.show(ui, |ui| {
                // As wide as the text, up to `width`. Longer text wraps.
                ui.set_max_width((width - frame.total_margin().sum().x).max(0.0));
                ui.horizontal_top(|ui| {
                    if is_error {
                        theme::badge(ui, "Error", BadgeStyle::Warning);
                    }
                    ui.add(Label::new(RichText::new(text).color(theme::TEXT_VALUE)).wrap());
                });
            });
        });
    redo_pass_if_resized(ctx, &area.response);
    Panel {
        rect: area.response.rect,
        corner_radius: theme::PANEL_CORNER_RADIUS,
        opacity,
    }
}

/// How long a toast shows, with its fades. An error stays longer than
/// information.
const fn toast_time(level: NoticeLevel) -> Duration {
    match level {
        NoticeLevel::Info => INFO_TOAST_TIME,
        NoticeLevel::Error => ERROR_TOAST_TIME,
    }
}

/// How opaque a toast is at `age`, for one shown for `time`. It rises over
/// `FADE` from 0 and falls the same way at the end.
fn toast_opacity(age: Duration, time: Duration) -> f32 {
    let remaining = time.saturating_sub(age);
    (age.min(remaining).as_secs_f32() / FADE.as_secs_f32()).min(1.0)
}

fn welcome(ctx: &Context, actions: &mut Vec<Action>) {
    let logo = logo_texture(ctx);
    let area = egui::Area::new(Id::unique(WELCOME))
        .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
        .fade_in(false)
        .show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add(Image::new(&logo).fit_to_exact_size(vec2(LOGO_SIZE, LOGO_SIZE)));
                ui.add_space(24.0);
                ui.label(
                    RichText::new(APPLICATION_NAME)
                        .size(28.0)
                        .color(theme::TEXT_VALUE),
                );
                ui.add_space(14.0);
                // Bigger than the toolbar's buttons, to suit the larger text.
                ui.spacing_mut().button_padding = vec2(18.0, 9.0);
                let open = egui::Button::new(RichText::new("Open (O)").size(16.0));
                if ui.add(open).clicked() {
                    actions.push(Action::Open);
                }
                ui.add_space(6.0);
                ui.label(RichText::new(WELCOME_HELP).color(theme::TEXT_LABEL));
            });
        });
    redo_pass_if_resized(ctx, &area.response);
}

/// The app icon as a texture. It is drawn again only when the display scale
/// changes, so it stays sharp.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // A logo of a few hundred pixels.
fn logo_texture(ctx: &Context) -> TextureHandle {
    let id = Id::unique("welcome-logo");
    let size = (LOGO_SIZE * ctx.pixels_per_point()).round().max(1.0) as u32;
    if let Some((cached_size, texture)) = ctx.data(|data| data.get_temp::<(u32, TextureHandle)>(id))
        && cached_size == size
    {
        return texture;
    }
    let pixels = size as usize;
    let image = ColorImage::from_rgba_unmultiplied([pixels, pixels], &app_icon::rasterize(size));
    let texture = ctx.load_texture("xl-view-logo", image, TextureOptions::LINEAR);
    ctx.data_mut(|data| data.insert_temp(id, (size, texture.clone())));
    texture
}

#[cfg(test)]
mod tests {
    use egui::{Event, Pos2, RawInput};
    use xl_view::decode::HISTOGRAM_BINS;

    use super::*;

    const SCREEN: egui::Vec2 = vec2(1200.0, 800.0);

    fn sections() -> Vec<InfoSection> {
        vec![InfoSection {
            kind: InfoSectionKind::Image,
            rows: vec![
                InfoRow::Text("File".to_owned(), "test.jxl".to_owned()),
                InfoRow::Histogram {
                    bins: [1; HISTOGRAM_BINS],
                    intensity_target: None,
                },
            ],
        }]
    }

    fn image_view(sections: &[InfoSection], info_visible: bool) -> ImageView<'_> {
        ImageView {
            file_name: "test.jxl",
            position: Some((3, 12)),
            info_visible,
            sections,
            status: OutputStatusLine {
                hdr_output: true,
                detail: "600 nits peak",
                warnings: &[],
            },
            exposure_stops: 0.0,
            background: BackgroundMode::Black,
            toolbar: ToolbarMode::Auto,
        }
    }

    /// Runs one pass at `time` seconds.
    fn run(ctx: &Context, screen: &Screen<'_>, events: &[Event], time: f64) -> ViewOutput {
        run_sized(ctx, screen, events, time, SCREEN)
    }

    /// Runs one pass at `time` seconds in a window of `size` points.
    fn run_sized(
        ctx: &Context,
        screen: &Screen<'_>,
        events: &[Event],
        time: f64,
        size: egui::Vec2,
    ) -> ViewOutput {
        run_with_toast(ctx, screen, events, time, size, None)
    }

    fn run_with_toast(
        ctx: &Context,
        screen: &Screen<'_>,
        events: &[Event],
        time: f64,
        size: egui::Vec2,
        toast: Option<&Toast<'_>>,
    ) -> ViewOutput {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
            time: Some(time),
            events: events.to_vec(),
            ..RawInput::default()
        };
        let mut out = ViewOutput::default();
        let mut output = ctx.run_ui(input, |ui| out = show(ui.ctx(), screen, toast, None));
        output.textures_delta.clear();
        out
    }

    fn context() -> Context {
        let ctx = Context::default();
        theme::install(&ctx);
        ctx
    }

    #[test]
    fn sidebar_appears_in_its_first_pass_and_stays_while_idle() {
        let ctx = context();
        let sections = sections();
        let screen = Screen::Image(image_view(&sections, true));
        let out = run(&ctx, &screen, &[], 0.0);
        let sidebar = out.panels[0];
        assert!((sidebar.rect.width() - SIDEBAR_WIDTH).abs() < 0.5);
        assert!((sidebar.rect.right() - (SCREEN.x - MARGIN)).abs() < 0.5);
        assert!((sidebar.rect.height() - (SCREEN.y - 2.0 * MARGIN)).abs() < 0.5);
        assert!((sidebar.opacity - 1.0).abs() < f32::EPSILON);
        // Long after the pointer last moved, only the sidebar remains.
        let out = run(&ctx, &screen, &[], 10.0);
        assert_eq!(out.panels.len(), 1);
    }

    /// Where the toolbar is, after a pointer movement shows it.
    fn toolbar_rect(ctx: &Context, view: ImageView<'_>, size: egui::Vec2) -> Rect {
        let moved = [Event::PointerMoved(pos2(300.0, 400.0))];
        let out = run_sized(ctx, &Screen::Image(view), &moved, 0.0, size);
        out.panels.last().unwrap().rect
    }

    #[test]
    fn pinned_toolbar_stays_and_hidden_toolbar_never_shows() {
        let ctx = context();
        let sections = sections();
        let screen = |toolbar| {
            Screen::Image(ImageView {
                toolbar,
                ..image_view(&sections, false)
            })
        };
        let moved = |x| [Event::PointerMoved(pos2(x, 400.0))];
        let pinned = screen(ToolbarMode::Pinned);
        run(&ctx, &pinned, &moved(300.0), 0.0);
        // Long after the pointer last moved.
        assert_eq!(run(&ctx, &pinned, &[], 10.0).panels.len(), 1);
        // Hidden, it fades out and stays out while the pointer moves.
        let hidden = screen(ToolbarMode::Hidden);
        run(&ctx, &hidden, &moved(310.0), 10.0);
        assert_eq!(run(&ctx, &hidden, &moved(320.0), 11.0).panels, []);
    }

    #[test]
    fn toolbar_keeps_its_place_for_every_file_name() {
        let ctx = context();
        let sections = sections();
        let bar = |file_name, position| {
            let view = ImageView {
                file_name,
                position,
                ..image_view(&sections, false)
            };
            toolbar_rect(&ctx, view, SCREEN)
        };
        let first = bar("a.jxl", Some((3, 12)));
        assert!((first.width() - SCREEN.x * TOOLBAR_WIDTH_SHARE).abs() < 0.5);
        assert!((first.center().x - SCREEN.x / 2.0).abs() < 0.5);
        assert!((first.bottom() - (SCREEN.y - MARGIN)).abs() < 0.5);
        assert_eq!(bar("a-much-longer-file-name.jxl", Some((4, 12))), first);
        // A name too long for the bar is shortened.
        let name = "a".repeat(400) + ".jxl";
        assert_eq!(bar(&name, Some((4, 12))), first);
    }

    #[test]
    fn toolbar_fits_the_window_and_moves_only_for_the_sidebar() {
        let ctx = context();
        let sections = sections();
        let bar =
            |info_visible, size| toolbar_rect(&ctx, image_view(&sections, info_visible), size);
        // On a wide window the bar reaches its largest width, and opening
        // the sidebar leaves it in place.
        let wide = vec2(2000.0, 800.0);
        let alone = bar(false, wide);
        assert!((alone.width() - TOOLBAR_MAX_WIDTH).abs() < 0.5);
        assert_eq!(bar(true, wide), alone);
        // On a narrower one it moves left until it clears the sidebar.
        let beside = bar(true, SCREEN);
        assert!((beside.right() - (SCREEN.x - SIDEBAR_SPACE)).abs() < 0.5);
        assert!(beside.left() >= MARGIN);
        // On a narrow one it keeps room for the name. Where even the sidebar
        // does not fit, it stays on screen.
        assert!((bar(false, vec2(640.0, 800.0)).width() - TOOLBAR_MIN_WIDTH).abs() < 0.5);
        assert!(bar(true, vec2(400.0, 800.0)).left() >= MARGIN - 0.5);
    }

    #[test]
    fn toolbar_stays_in_front_of_a_newly_opened_sidebar() {
        let ctx = context();
        let sections = sections();
        // Too narrow for the bar beside the sidebar, so the two overlap.
        let size = vec2(600.0, 800.0);
        let moved = [Event::PointerMoved(pos2(100.0, 400.0))];
        run_sized(
            &ctx,
            &Screen::Image(image_view(&sections, false)),
            &moved,
            0.0,
            size,
        );
        let open = Screen::Image(image_view(&sections, true));
        let out = run_sized(&ctx, &open, &moved, 0.01, size);
        let both = out.panels[0].rect.intersect(out.panels[1].rect);
        assert!(both.is_positive());
        let front = ctx.layer_id_at(both.center()).map(|layer| layer.id);
        assert_eq!(front, Some(Id::unique(TOOLBAR)));
    }

    #[test]
    fn toolbar_grows_instead_of_squeezing_its_items() {
        // Too narrow for the bar beside the open sidebar. The bar grows past
        // the room it gets. Laid out from the right edge, it would keep that
        // width and squeeze its items over each other.
        let ctx = context();
        let sections = sections();
        let size = vec2(600.0, 800.0);
        let room = size.x - SIDEBAR_SPACE - MARGIN;
        assert!(toolbar_rect(&ctx, image_view(&sections, true), size).width() > room + 1.0);
    }

    #[test]
    fn welcome_and_blank_screens_have_no_panels() {
        let ctx = context();
        assert_eq!(run(&ctx, &Screen::Welcome, &[], 0.0).panels, []);
        assert_eq!(run(&ctx, &Screen::Blank, &[], 0.0).panels, []);
    }

    #[test]
    fn toolbar_height_matches_the_toast_offset() {
        let ctx = context();
        let sections = sections();
        let bar = toolbar_rect(&ctx, image_view(&sections, false), SCREEN);
        assert!((bar.height() - TOOLBAR_HEIGHT).abs() < 0.5);
    }

    /// Where the toast is, held at full opacity, and whether it is the last
    /// panel.
    fn toast_rect(
        ctx: &Context,
        screen: &Screen<'_>,
        notice: &Notice,
        size: egui::Vec2,
    ) -> Option<Rect> {
        let toast = Toast {
            notice,
            age: Duration::from_secs(1),
        };
        let out = run_with_toast(ctx, screen, &[], 0.0, size, Some(&toast));
        let panel = out.panels.last()?;
        assert!((panel.opacity - 1.0).abs() < f32::EPSILON);
        Some(panel.rect)
    }

    #[test]
    fn toast_sits_above_the_toolbar_and_wraps_long_text() {
        let ctx = context();
        let sections = sections();
        for info_visible in [false, true] {
            let view = || image_view(&sections, info_visible);
            let bar = toolbar_rect(&ctx, view(), SCREEN);
            let screen = Screen::Image(view());
            let short = toast_rect(&ctx, &screen, &Notice::error("Failed"), SCREEN).unwrap();
            assert!((short.bottom() - (bar.top() - TOAST_GAP)).abs() < 0.5);
            assert!((short.center().x - bar.center().x).abs() < 0.5);
            assert!(short.width() < bar.width());
            // A long text wraps within the toolbar's width.
            let long = Notice::error("Failed to open image.jxl ".repeat(10));
            let long = toast_rect(&ctx, &screen, &long, SCREEN).unwrap();
            assert!(long.width() <= bar.width() + 0.5);
            assert!(long.height() > short.height());
            assert!((long.bottom() - short.bottom()).abs() < 0.5);
        }
    }

    #[test]
    fn toast_stays_readable_beside_the_sidebar_of_a_narrow_window() {
        // The sidebar leaves no room for the toolbar here.
        let ctx = context();
        let sections = sections();
        let size = vec2(400.0, 600.0);
        let screen = Screen::Image(image_view(&sections, true));
        let toast = |text| toast_rect(&ctx, &screen, &Notice::error(text), size).unwrap();
        let short = toast("Failed");
        let long = toast("Failed to inspect the image folder: permission denied");
        assert!(long.width() > size.x / 2.0);
        assert!(long.height() < 2.0 * short.height());
        for rect in [short, long] {
            assert!(rect.left() >= MARGIN - 0.5);
            assert!(rect.right() <= size.x - MARGIN + 0.5);
            assert!((rect.bottom() - long.bottom()).abs() < 0.5);
        }
    }

    #[test]
    fn toast_keeps_its_place_on_the_welcome_screen() {
        let ctx = context();
        let notice = Notice::info("No next image in this folder");
        let toast = toast_rect(&ctx, &Screen::Welcome, &notice, SCREEN).unwrap();
        let bottom = SCREEN.y - MARGIN - TOOLBAR_HEIGHT - TOAST_GAP;
        assert!((toast.bottom() - bottom).abs() < 0.5);
        assert!((toast.center().x - SCREEN.x / 2.0).abs() < 0.5);
    }

    #[test]
    fn toast_fades_in_holds_and_fades_out() {
        let time = INFO_TOAST_TIME;
        let opacity = |age| toast_opacity(age, time);
        assert!(opacity(Duration::ZERO).abs() < f32::EPSILON);
        assert!((opacity(FADE / 2) - 0.5).abs() < 0.01);
        assert!((opacity(time / 2) - 1.0).abs() < f32::EPSILON);
        assert!((opacity(time.saturating_sub(FADE / 2)) - 0.5).abs() < 0.01);
        assert!(opacity(time).abs() < f32::EPSILON);
    }

    #[test]
    fn an_error_toast_stays_longer_than_information() {
        let ctx = context();
        let age = Duration::from_secs(3);
        let shown = |notice: &Notice| {
            let toast = Toast { notice, age };
            !run_with_toast(&ctx, &Screen::Welcome, &[], 0.0, SCREEN, Some(&toast))
                .panels
                .is_empty()
        };
        assert!(!shown(&Notice::info("No next image in this folder")));
        assert!(shown(&Notice::error("Failed to open image.jxl")));
    }

    #[test]
    fn progress_fades_in_again_after_a_toast() {
        let ctx = context();
        let progress = Progress {
            text: "Still opening image.jxl…".to_owned(),
            age: 2 * PROGRESS_DELAY,
        };
        let toast = Toast {
            notice: &Notice::info("Toolbar pinned"),
            age: INFO_TOAST_TIME + FADE / 2,
        };
        let mut panel = None;
        let mut output = ctx.run_ui(RawInput::default(), |ui| {
            panel = show_progress(ui.ctx(), &progress, Some(&toast), false);
        });
        output.textures_delta.clear();
        assert!((panel.unwrap().opacity - 0.5).abs() < 0.01);
    }

    #[test]
    fn exposure_labels_are_short() {
        assert_eq!(exposure_label(0.0), "0 EV");
        assert_eq!(exposure_label(0.001), "0 EV");
        assert_eq!(exposure_label(0.7), "+0.7 EV");
        assert_eq!(exposure_label(-1.25), "-1.25 EV");
        assert_eq!(exposure_label(2.0), "+2 EV");
    }

    // The tests place each bin at its own index on the x axis, so a point's x
    // is its bin.
    const PLOT: Rect = Rect::from_min_max(Pos2::ZERO, pos2(125.0, 50.0));

    #[test]
    #[expect(clippy::cast_precision_loss)] // A bin index.
    fn an_sdr_histogram_has_no_curve_above_sdr_white() {
        assert_eq!(curve_points(&[0; HISTOGRAM_BINS], PLOT, |bin| bin), []);
        let mut bins = [0; HISTOGRAM_BINS];
        bins[40..HISTOGRAM_REFERENCE_WHITE_BIN].fill(5);
        let points = curve_points(&bins, PLOT, |bin| bin);
        let sdr_white = HISTOGRAM_REFERENCE_WHITE_BIN as f32;
        assert!(
            points.iter().all(|point| point.x <= sdr_white),
            "{points:?}"
        );
    }

    #[test]
    fn a_single_bright_pixel_stays_visible_on_the_curve() {
        let mut bins = [0; HISTOGRAM_BINS];
        bins[60] = 10_000_000;
        bins[100] = 1;
        let points = curve_points(&bins, PLOT, |bin| bin);
        let height = |x: f32| {
            let point = points.iter().find(|point| (point.x - x).abs() < 0.01);
            PLOT.bottom() - point.expect("a point in the bin").y
        };
        assert!((height(60.5) - PLOT.height()).abs() < 0.01);
        assert!(height(100.5) >= 1.0);
    }
}
