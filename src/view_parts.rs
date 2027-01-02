//! What the generators' right-panel views are built from — Text to Image,
//! Text to Video ([`crate::generate`]) and Pixal3D ([`crate::pixal3d`]) — so
//! they keep one look:
//!
//! - the settings bar: a sunk pill of segments ([`segments`], [`segment`]),
//!   each a setting's name over its value, with the open one's controls over
//!   them ([`settings_well`]): sliders ([`slider_row`]), one of a few values
//!   ([`choice_row`]) or the seed ([`seed_editor`]);
//! - the log's row and its console ([`log_row`], [`console`]);
//! - the setup card's wide button ([`wide_button`]), and the card itself while
//!   the view runs on another PC ([`host_card`]) or needs one ([`link_card`]).

use eframe::egui;
use egui::{Align, Color32, CornerRadius, Layout, RichText};

use crate::settings::hairline;
use crate::slider::PillSlider;
use crate::tag_manager::{at, bold, chip_fill, faint, medium, semibold, well};
use crate::theme::*;

const GREEN: Color32 = Color32::from_rgb(46, 160, 67);
const RED: Color32 = Color32::from_rgb(220, 70, 70);

/// The heights of a view's rows, and the gap between them.
pub(crate) const BAR_H: f32 = 52.0;
pub(crate) const GAP: f32 = 12.0;
pub(crate) const LOG_ROW_H: f32 = 24.0;
pub(crate) const CONSOLE_GAP: f32 = 8.0;
pub(crate) const CONSOLE_H: f32 = 140.0;

/// What a bar holds sits this far in from its edge: 40 tall.
pub(crate) const INSET: f32 = 6.0;

/// An open setting, over the bar's segments: where its first row starts
/// under the bar's top edge, a row's height, and what's under its last row
/// (space, the hairline, space).
pub(crate) const EDITOR_TOP: f32 = 12.0;
pub(crate) const EDITOR_ROW_H: f32 = 32.0;
pub(crate) const EDITOR_FOOT: f32 = 10.0 + 1.0 + 5.0;

/// How much taller the settings bar is with a setting open whose controls
/// are `rows` tall.
pub(crate) fn editor_room(rows: f32) -> f32 {
    EDITOR_TOP - INSET + rows + EDITOR_FOOT
}

/// The settings bar's well and, with a setting open (`room`: what that adds
/// to its height), the setting's controls over a hairline. Gives back where
/// the segments go.
pub(crate) fn settings_well(ui: &mut egui::Ui, room: Option<f32>, editor: impl FnOnce(&mut egui::Ui)) -> egui::Rect {
    let height = BAR_H + room.unwrap_or(0.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), height), egui::Sense::hover());
    ui.painter().rect(rect, BAR_H / 2.0, well(), egui::Stroke::new(1.0_f32, hairline()), egui::StrokeKind::Inside);
    let row = egui::Rect::from_min_max(
        egui::pos2(rect.left() + INSET, rect.bottom() - BAR_H + INSET),
        egui::pos2(rect.right() - INSET, rect.bottom() - INSET),
    );
    if room.is_some() {
        let y = row.top() - 5.5;
        ui.painter().line_segment(
            [egui::pos2(rect.left() + 16.0, y), egui::pos2(rect.right() - 16.0, y)],
            egui::Stroke::new(1.0_f32, hairline()),
        );
        let controls = egui::Rect::from_min_max(
            egui::pos2(rect.left() + 14.0, rect.top() + EDITOR_TOP),
            egui::pos2(rect.right() - 14.0, row.top() - EDITOR_FOOT),
        );
        let mut ui = ui.new_child(egui::UiBuilder::new().max_rect(controls).layout(Layout::top_down(Align::Min)));
        ui.spacing_mut().item_spacing.y = 0.0;
        editor(&mut ui);
    }
    row
}

/// The settings bar's segments across `row`, as wide as their `weights` say,
/// each drawn by `draw` (its place among them, where it goes, and whether
/// it's the `open` one). Gives back the one clicked.
pub(crate) fn segments(
    ui: &mut egui::Ui,
    row: egui::Rect,
    weights: &[f32],
    open: Option<usize>,
    mut draw: impl FnMut(&mut egui::Ui, usize, egui::Rect, bool) -> egui::Response,
) -> Option<usize> {
    // Between two: a hairline with 2 either side.
    const BETWEEN: f32 = 5.0;
    let between = BETWEEN * (weights.len() as f32 - 1.0);
    let unit = (row.width() - between) / weights.iter().sum::<f32>();
    let mut left = row.left();
    let mut clicked = None;
    for (i, weight) in weights.iter().enumerate() {
        let rect = egui::Rect::from_min_size(egui::pos2(left, row.top()), egui::vec2(unit * weight, row.height()));
        // (No line beside the open one: its pill is the edge.)
        if i > 0 && open != Some(i) && open != Some(i - 1) {
            let x = left - BETWEEN / 2.0;
            ui.painter().line_segment(
                [egui::pos2(x, row.top() + 10.0), egui::pos2(x, row.bottom() - 10.0)],
                egui::Stroke::new(1.0_f32, hairline()),
            );
        }
        if draw(ui, i, rect, open == Some(i)).clicked() {
            clicked = Some(i);
        }
        left = rect.right() + BETWEEN;
    }
    clicked
}

/// What a [`segment`] says.
pub(crate) struct Segment {
    pub name: &'static str,
    pub value: String,
    /// The setting in full, before its value where that's cut short.
    pub tip: &'static str,
    /// On its hover while the whole value shows.
    pub hover: Option<String>,
    /// Before the value, where there's room for both.
    pub icon: Option<egui::ImageSource<'static>>,
}

/// One segment of the settings bar over `rect`: the setting's name over its
/// value (cut short, if it must be, with the whole of it on hover), on a
/// raised pill while it's the `open` one. `view` tells one view's segments
/// from another's.
pub(crate) fn segment(
    ui: &mut egui::Ui,
    rect: egui::Rect,
    view: impl std::hash::Hash + std::fmt::Debug,
    says: Segment,
    open: bool,
) -> egui::Response {
    let Segment { name, value, tip, hover, icon } = says;
    let id = egui::Id::new((view, name));
    let mut resp = ui.interact(rect, id, egui::Sense::click()).on_hover_cursor(egui::CursorIcon::PointingHand);
    resp.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Button, true, open, format!("{tip}: {value}"))
    });
    let ring = ui.ctx().animate_bool(id.with("ring"), open);
    if !ui.is_rect_visible(rect) {
        return resp;
    }
    let hot = resp.hovered() || resp.has_focus();
    if open {
        ui.painter().rect_filled(rect, rect.height() / 2.0, chip_fill(hot));
    } else if hot {
        ui.painter().rect_filled(rect, rect.height() / 2.0, TEXT().gamma_multiply(0.05));
    }
    // The open one is ringed, as an open Settings dropdown is.
    crate::settings::paint_open_ring(ui.painter(), rect, rect.height() / 2.0, ring);
    // The value starts with its icon where there's room for both (a video's
    // five segments leave its size none).
    let whole = ui.painter().layout_no_wrap(value.clone(), bold(13.0), TEXT()).size().x;
    let icon = icon.filter(|_| whole + 18.0 + 6.0 <= rect.width() - 12.0);
    let (icon_w, icon_gap) = if icon.is_some() { (18.0, 6.0) } else { (0.0, 0.0) };
    let room = (rect.width() - 12.0 - icon_w - icon_gap).max(0.0);
    let name_ink = if open { MUTED() } else { faint() };
    let (name, text, name_h, text_h) = ui.fonts_mut(|f| {
        let name = f.layout_no_wrap(name.to_string(), semibold(10.5), name_ink);
        let mut job = egui::text::LayoutJob::simple_singleline(value.clone(), bold(13.0), TEXT());
        job.wrap = egui::text::TextWrapping::truncate_at_width(room);
        (name, f.layout_job(job), f.row_height(&semibold(10.5)), f.row_height(&bold(13.0)))
    });
    if text.elided {
        resp = resp.on_hover_text(format!("{tip}: {value}"));
    } else if let Some(hover) = hover {
        resp = resp.on_hover_text(hover);
    }
    let top = rect.center().y - (name_h + text_h) / 2.0;
    ui.painter().galley(egui::pos2(rect.center().x - name.size().x / 2.0, top), name, name_ink);
    let mut x = rect.center().x - (icon_w + icon_gap + text.size().x) / 2.0;
    let mid = top + name_h + text_h / 2.0;
    if let Some(icon) = icon {
        let slot = egui::Rect::from_min_size(egui::pos2(x, mid - icon_w / 2.0), egui::Vec2::splat(icon_w));
        egui::Image::new(icon).tint(icon_tint(MUTED())).paint_at(ui, slot);
        x += icon_w + icon_gap;
    }
    ui.painter().galley(egui::pos2(x, mid - text.size().y / 2.0), text, TEXT());
    resp
}

/// A row of an open setting holding `slider` — its pill, then its track
/// across what's left — after `label`, if it has one.
pub(crate) fn slider_row(ui: &mut egui::Ui, label: Option<&str>, slider: PillSlider<'_>) {
    let (row, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), EDITOR_ROW_H), egui::Sense::hover());
    let mut ui = at(ui, row);
    ui.spacing_mut().item_spacing.x = 12.0;
    if let Some(label) = label {
        ui.add(egui::Label::new(RichText::new(label).font(medium(12.5)).color(MUTED())));
    }
    // (The track takes the row: the slider keeps it to what's there.)
    ui.spacing_mut().slider_width = f32::INFINITY;
    ui.add(slider);
}

/// A row of an open setting holding a few values to choose one of: `label`,
/// then a pill for each, the chosen one raised.
pub(crate) fn choice_row<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    label: &str,
    value: &mut T,
    choices: &[(T, &str)],
) {
    const CHOICE: egui::Vec2 = egui::vec2(64.0, 28.0);
    const BETWEEN: f32 = 4.0;
    let (row, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), EDITOR_ROW_H), egui::Sense::hover());
    at(ui, row).add(egui::Label::new(RichText::new(label).font(medium(12.5)).color(MUTED())));
    let id = egui::Id::new(id);
    let width = (CHOICE.x + BETWEEN) * choices.len() as f32 - BETWEEN;
    for (i, (choice, name)) in choices.iter().enumerate() {
        let rect = egui::Rect::from_min_size(
            egui::pos2(row.right() - width + (CHOICE.x + BETWEEN) * i as f32, row.center().y - CHOICE.y / 2.0),
            CHOICE,
        );
        let chosen = value == choice;
        let resp = ui.interact(rect, id.with(i), egui::Sense::click()).on_hover_cursor(egui::CursorIcon::PointingHand);
        resp.widget_info(|| {
            egui::WidgetInfo::selected(egui::WidgetType::RadioButton, true, chosen, format!("{label}: {name}"))
        });
        let hot = resp.hovered() || resp.has_focus();
        if chosen {
            ui.painter().rect_filled(rect, CHOICE.y / 2.0, chip_fill(hot));
        } else if hot {
            ui.painter().rect_filled(rect, CHOICE.y / 2.0, TEXT().gamma_multiply(0.05));
        }
        let ink = if chosen || hot { TEXT() } else { MUTED() };
        let text = ui.painter().layout_no_wrap(name.to_string(), semibold(12.5), ink);
        ui.painter().galley(rect.center() - text.size() / 2.0, text, ink);
        if resp.clicked() {
            *value = *choice;
        }
    }
}

/// The seed as its segment shows it.
pub(crate) fn seed_text(random: bool, seed: i64) -> String {
    if random { "Random".to_string() } else { seed.to_string() }
}

/// The Seed setting, open: a new seed each run or, with that off, the one
/// in the number box. `random_tip` and `seed_tip`: what each is, on hover.
pub(crate) fn seed_editor(ui: &mut egui::Ui, random: &mut bool, seed: &mut i64, random_tip: &str, seed_tip: &str) {
    let (row, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), EDITOR_ROW_H), egui::Sense::hover());
    let mut ui = at(ui, row);
    ui.spacing_mut().item_spacing.x = 12.0;
    ui.add(egui::Label::new(RichText::new("Random").font(medium(12.5)).color(MUTED())));
    crate::settings::switch(&mut ui, random).on_hover_text(random_tip);
    if !*random {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| seed_field(ui, seed, seed_tip));
    }
}

/// The seed's number box, in the look of the sliders' value pills: click it
/// to type, or drag across it.
fn seed_field(ui: &mut egui::Ui, seed: &mut i64, tip: &str) {
    const SIZE: egui::Vec2 = egui::vec2(150.0, 24.0);
    let (fill, edge, ink) = crate::slider::pill_colors();
    ui.allocate_ui_with_layout(SIZE, Layout::centered_and_justified(egui::Direction::TopDown), |ui| {
        let style = ui.style_mut();
        style.spacing.interact_size = SIZE;
        style.spacing.button_padding = egui::vec2(10.0, 0.0);
        style.override_font_id = Some(egui::FontId::proportional(13.0));
        let visuals = &mut style.visuals;
        visuals.text_edit_bg_color = Some(fill);
        visuals.selection.stroke = egui::Stroke::new(1.0_f32, selection_outline());
        // Explicit: the Light theme's widget text is white (for its blue
        // buttons).
        visuals.override_text_color = Some(ink);
        for widget in [&mut visuals.widgets.inactive, &mut visuals.widgets.hovered, &mut visuals.widgets.active] {
            widget.bg_fill = fill;
            widget.weak_bg_fill = fill;
            widget.bg_stroke = egui::Stroke::new(1.0_f32, edge);
            widget.fg_stroke.color = ink;
            widget.corner_radius = CornerRadius::same(12);
            widget.expansion = 0.0;
        }
        ui.add(egui::DragValue::new(seed)).on_hover_text(tip)
    });
}

/// The dot the header's setup button (`button`) carries while its card has
/// something to see to: on its shoulder, ringed in the panel's colour so it
/// reads as a dot on the button rather than a bite out of it.
pub(crate) fn setup_dot(ui: &egui::Ui, button: egui::Rect) {
    let at = button.center() + egui::vec2(12.5, -12.5);
    ui.painter().circle_filled(at, 5.0, PANEL());
    ui.painter().circle_filled(at, 3.5, selection_outline());
}

/// A pill-shaped button as wide as its column, 36 tall. Not `enabled`, it
/// only shows.
pub(crate) fn wide_button(ui: &mut egui::Ui, label: &str, enabled: bool) -> egui::Response {
    let sense = if enabled { egui::Sense::click() } else { egui::Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 36.0), sense);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled, label));
    if ui.is_rect_visible(rect) {
        let ink = if enabled { TEXT() } else { faint() };
        let fill = if !enabled {
            FIELD().gamma_multiply(0.6)
        } else if resp.is_pointer_button_down_on() {
            FIELD2().lerp_to_gamma(ink, 0.05)
        } else if resp.hovered() || resp.has_focus() {
            FIELD2().lerp_to_gamma(ink, 0.12)
        } else {
            FIELD2()
        };
        ui.painter().rect_filled(rect, 18.0, fill);
        let text = ui.painter().layout_no_wrap(label.to_string(), semibold(12.5), ink);
        ui.painter().galley(rect.center() - text.size() / 2.0, text, ink);
    }
    if enabled { resp.on_hover_cursor(egui::CursorIcon::PointingHand) } else { resp }
}

/// What a view's status says where its models don't run on this computer
/// ([`crate::link::runs_here`]) and no PC is connected to run them on.
pub(crate) const NO_PC: &str = "Connect a PC";

/// The setup card there: that it takes another PC with a `card` ("an NVIDIA
/// card"), what is `missing` for that ([`crate::link::missing`]), and the way
/// to Link's settings. True once that was clicked.
pub(crate) fn link_card(ui: &mut egui::Ui, card: &str, missing: &str) -> bool {
    let line = |ui: &mut egui::Ui, text: RichText| ui.add(egui::Label::new(text).wrap());
    line(ui, RichText::new("Runs on another PC").font(semibold(13.0)).color(TEXT()));
    ui.add_space(4.0);
    let why = format!("This needs {card}, which this computer doesn't have. It can use a PC's over Link.");
    line(ui, RichText::new(why).font(medium(11.5)).color(MUTED()));
    ui.add_space(8.0);
    line(ui, RichText::new(missing).font(medium(11.5)).color(TEXT()));
    ui.add_space(12.0);
    let open = wide_button(ui, "Open Link settings", true).clicked();
    if open {
        crate::settings::ask_for_tab(ui.ctx(), crate::settings::SettingsTab::Link);
    }
    open
}

/// The setup card while a Link host runs a view's jobs: which, and `note`,
/// how that PC is doing.
pub(crate) fn host_card(ui: &mut egui::Ui, host: &str, note: &str) {
    ui.add(
        egui::Label::new(RichText::new(format!("Runs on {host}")).font(semibold(13.0)).color(TEXT())).truncate(),
    )
    .on_hover_text("Settings → Link: this PC uses that PC's GPU and models");
    ui.add_space(4.0);
    ui.add(egui::Label::new(RichText::new(note).font(medium(11.5)).color(MUTED())).wrap());
}

/// The row under the settings: "Log", which opens the console under it
/// (`show`), and at the row's end the icon that copies the `log` (`flash`:
/// when it last did, and whether it could). `view` tells one view's from
/// another's.
pub(crate) fn log_row(
    ui: &mut egui::Ui,
    view: &str,
    show: &mut bool,
    flash: &mut Option<(std::time::Instant, bool)>,
    log: &[String],
) {
    let (row, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), LOG_ROW_H), egui::Sense::hover());

    // (The arrow's picture is smaller than its square: the pill starts
    // before the row, so the arrow lines up with what's over it.)
    let label = ui.painter().layout_no_wrap("Log".to_string(), semibold(12.0), MUTED());
    let pill = egui::Rect::from_min_size(
        egui::pos2(row.left() - 4.0, row.top()),
        egui::vec2(2.0 + 16.0 + 2.0 + label.size().x + 10.0, LOG_ROW_H),
    );
    let toggle = ui
        .interact(pill, ui.id().with(("t2i_log", view)), egui::Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    toggle.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::CollapsingHeader, true, *show, "Log"));
    let hot = toggle.hovered() || toggle.has_focus();
    if hot {
        ui.painter().rect_filled(pill, LOG_ROW_H / 2.0, TEXT().gamma_multiply(0.06));
    }
    let ink = if hot { TEXT() } else { MUTED() };
    let arrow = if *show {
        egui::include_image!("../icons/arrow_drop_down.svg")
    } else {
        egui::include_image!("../icons/arrow_right.svg")
    };
    let slot = egui::Rect::from_min_size(egui::pos2(pill.left() + 2.0, pill.center().y - 8.0), egui::Vec2::splat(16.0));
    egui::Image::new(arrow).tint(icon_tint(ink)).paint_at(ui, slot);
    let label = ui.painter().layout_no_wrap("Log".to_string(), semibold(12.0), ink);
    ui.painter().galley(egui::pos2(slot.right() + 2.0, pill.center().y - label.size().y / 2.0), label, ink);
    if toggle.clicked() {
        *show = !*show;
    }

    // Copy: the icon is green (copied) or red (it failed) for a moment
    // after a click. With nothing logged it only shows.
    const COPY_FLASH_SECS: f32 = 0.9;
    let copied = match flash {
        Some((when, ok)) if when.elapsed().as_secs_f32() < COPY_FLASH_SECS => {
            ui.ctx().request_repaint(); // so the flash ends by itself
            Some(*ok)
        }
        _ => None,
    };
    let enabled = !log.is_empty();
    let button = egui::Rect::from_min_max(egui::pos2(row.right() - 26.0, row.top()), row.max);
    let sense = if enabled { egui::Sense::click() } else { egui::Sense::hover() };
    let copy = ui.interact(button, ui.id().with(("t2i_copy_log", view)), sense).on_hover_text(match copied {
        Some(true) => "Copied!",
        Some(false) => "Copy failed",
        None => "Copy the log",
    });
    copy.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled, "Copy the log"));
    let hot = enabled && (copy.hovered() || copy.has_focus());
    if hot {
        ui.painter().rect_filled(button, 12.0, TEXT().gamma_multiply(0.08));
    }
    let tint = match copied {
        Some(true) => GREEN,
        Some(false) => RED,
        None if !enabled => icon_tint(MUTED()).gamma_multiply(0.45),
        None => icon_tint(if hot { TEXT() } else { MUTED() }),
    };
    let icon = egui::Rect::from_center_size(button.center(), egui::Vec2::splat(16.0));
    egui::Image::new(egui::include_image!("../icons/copy.svg")).tint(tint).paint_at(ui, icon);
    if copy.clicked() {
        // (Through arboard itself, which says whether it worked.)
        let ok = arboard::Clipboard::new().and_then(|mut c| c.set_text(log.join("\n"))).is_ok();
        *flash = Some((std::time::Instant::now(), ok));
    }
}

/// The log's console: a well that holds its height whatever is logged,
/// following the last line as lines come.
pub(crate) fn console(ui: &mut egui::Ui, view: &str, log: &[String]) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), CONSOLE_H), egui::Sense::hover());
    ui.painter().rect(
        rect,
        16.0,
        crate::theme::console_bg(),
        egui::Stroke::new(1.0_f32, hairline()),
        egui::StrokeKind::Inside,
    );
    let inner = rect.shrink(10.0);
    let mut ui = ui.new_child(egui::UiBuilder::new().max_rect(inner).layout(Layout::top_down(Align::Min)));
    egui::ScrollArea::vertical()
        .id_salt(("t2i_console", view))
        .max_height(inner.height())
        .auto_shrink([false, false])
        .stick_to_bottom(true)
        .show(&mut ui, |ui| {
            // Keep scrolling while a text selection is dragged past the edge.
            crate::drag_select_autoscroll(ui);
            if log.is_empty() {
                ui.label(RichText::new("Log output will appear here.").color(MUTED()).monospace().size(12.0));
            } else {
                for line in log {
                    ui.label(RichText::new(line).color(TEXT()).monospace().size(12.0));
                }
            }
        });
}
