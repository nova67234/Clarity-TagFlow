//! Pixal3D's right-panel view, in the generators' layout (Text to Image, see
//! `generate/image_view.rs`), one column from the top:
//!
//! - the header: the orb, the title over the status, and the setup button;
//! - the picture box, which has the height the rest leaves it: the picture
//!   selected in the browser, its name, and Generate 3D;
//! - the settings bar: the resolution, the quality (each stage's steps and
//!   guidance), the mesh's size and the seed, each opening over the bar, one
//!   at a time;
//! - the log.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use eframe::egui;
use egui::{Align, Color32, Layout, Margin, RichText};

use super::remote::{self, Place};
use super::{Installed, Pixal3DState, RESOLUTIONS, SHAPE, STRUCTURE, Stage, TEXTURE, TEXTURE_SIZES, TRIANGLES};
use crate::settings::hairline;
use crate::slider::PillSlider;
use crate::tag_manager::{HEADER_H, PillLook, at, faint, medium, pill, pill_width, semibold, view_header, well};
use crate::theme::*;
use crate::view_parts::*;

const GREEN: Color32 = Color32::from_rgb(46, 160, 67);
const RED: Color32 = Color32::from_rgb(220, 70, 70);

/// The settings of the bar under the picture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Setting {
    Resolution,
    Quality,
    Mesh,
    Seed,
}

const SETTINGS: [Setting; 4] = [Setting::Resolution, Setting::Quality, Setting::Mesh, Setting::Seed];

/// The picture box is never shorter: a thumbnail over its row.
const PICTURE_MIN_H: f32 = 180.0;
/// The picture box's row: the picture's name and Generate 3D.
const FOOTER_H: f32 = 36.0;
/// The line over the quality's columns, saying which is which.
const COLUMNS_H: f32 = 16.0;

/// How tall `setting`'s controls are.
fn controls_height(setting: Setting) -> f32 {
    match setting {
        Setting::Resolution | Setting::Mesh => 2.0 * EDITOR_ROW_H,
        Setting::Quality => COLUMNS_H + 3.0 * EDITOR_ROW_H,
        Setting::Seed => EDITOR_ROW_H,
    }
}

/// The view, in what's left of the right panel's card. `current_image`: the
/// file selected in the browser, which the model is made from.
pub fn show(ui: &mut egui::Ui, state: &mut Pixal3DState, current_image: Option<&Path>) {
    super::drain_runner(state, ui.ctx());
    let place = remote::place();

    // What's under the picture is settled before any of it is drawn: a click
    // in one row mustn't change another's height in the frame they were
    // measured for.
    let open = state.open_setting;
    let log = state.show_log;
    let below = GAP
        + BAR_H
        + open.map_or(0.0, |open| editor_room(controls_height(open)))
        + GAP
        + LOG_ROW_H
        + if log { CONSOLE_GAP + CONSOLE_H } else { 0.0 };
    let room = ui.available_height();
    let picture_h = (room - HEADER_H - GAP - below).max(PICTURE_MIN_H);

    let mut column = |ui: &mut egui::Ui| {
        // (The gaps are given in full.)
        ui.spacing_mut().item_spacing.y = 0.0;
        header(ui, state, &place);
        ui.add_space(GAP);
        picture_box(ui, state, &place, current_image, picture_h);
        ui.add_space(GAP);
        settings_bar(ui, state, open);
        ui.add_space(GAP);
        log_row(ui, "Pixal3D", &mut state.show_log, &mut state.copy_flash, &state.log);
        if log {
            ui.add_space(CONSOLE_GAP);
            console(ui, "Pixal3D", &state.log);
        }
    };
    if HEADER_H + GAP + picture_h + below > room + 0.5 {
        // Too short for all of it (a small window with a setting and the log
        // open): the view scrolls, its bar in the card's margin.
        const SCROLL_GUTTER: f32 = 12.0;
        let mut wide = crate::edge_scroll_ui(ui, SCROLL_GUTTER);
        egui::ScrollArea::vertical().id_salt("pixal3d_view").auto_shrink([false, false]).show(&mut wide, |ui| {
            ui.set_max_width(ui.available_width() - SCROLL_GUTTER);
            column(ui);
        });
        crate::edge_scroll_done(ui, &wide, SCROLL_GUTTER);
    } else {
        ui.scope(column);
    }
}

/// The status line and its colour. Until a run can start it says what is
/// needed (the setup button has it): "Ready" would send a first run nowhere,
/// and a setup calls itself done without nvdiffrast, which it can't bundle.
fn shown_status<'a>(state: &'a Pixal3DState, place: &Place) -> (&'a str, Color32) {
    if state.status_err {
        (&state.status, RED)
    } else if state.running {
        (&state.status, ACCENT1())
    } else if let Place::Nowhere(_) = place {
        (NO_PC, ACCENT1())
    } else if !place.ready() {
        ("Setup needed", ACCENT1())
    } else {
        (&state.status, GREEN)
    }
}

/// The header: the orb, the title with the status under it, and the setup
/// button, which carries a dot while its card has something to see to.
fn header(ui: &mut egui::Ui, state: &mut Pixal3DState, place: &Place) {
    let (status, color) = shown_status(state, place);
    let status = status.to_string();
    state.orb.set_state(if state.status_err {
        crate::ai_orb::OrbState::Error
    } else if state.running {
        crate::ai_orb::OrbState::Thinking
    } else {
        crate::ai_orb::OrbState::Idle
    });
    let gear = view_header(ui, &mut state.orb, None, "Pixal3D", &status, color, "Setup", state.show_setup);
    if !place.ready() && ui.is_rect_visible(gear.rect) {
        setup_dot(ui, gear.rect);
    }
    if gear.clicked() {
        state.show_setup = !state.show_setup;
    }
    setup_card(&gear, state, place);
}

/// The setup card's width.
const SETUP_W: f32 = 248.0;

/// The card under the setup button: Setup Requirements and how far it got,
/// and the Hugging Face token for a gated model of one's own — or, where runs
/// go to a Link host, which; and where they can't, how to get one.
fn setup_card(anchor: &egui::Response, state: &mut Pixal3DState, place: &Place) {
    if !state.show_setup {
        return;
    }
    // (The card closes on Escape by itself.)
    let mut open = true;
    let (mut run, mut left) = (false, false);
    egui::Popup::from_response(anchor)
        .open_bool(&mut open)
        .align(egui::RectAlign::BOTTOM_END)
        .width(SETUP_W)
        .gap(6.0)
        .frame(crate::float_card_frame(18).inner_margin(Margin::same(14)))
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            ui.set_width(SETUP_W - 28.0);
            match place {
                Place::Here(installed) => run = setup_controls(ui, state, *installed),
                Place::Host { name, ready: true } => host_card(ui, name, "Its GPU and models"),
                Place::Host { name, .. } => {
                    host_card(ui, name, "Pixal3D isn't set up there yet: open it on that PC and run Setup Requirements.");
                }
                Place::Nowhere(missing) => left = link_card(ui, "an NVIDIA card", missing),
            }
        });
    state.show_setup = open && !run && !left;
    if run {
        super::start_setup(state, &anchor.ctx);
    }
}

/// What the setup card holds. True when Setup Requirements was clicked.
fn setup_controls(ui: &mut egui::Ui, state: &mut Pixal3DState, installed: Installed) -> bool {
    let (row, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 20.0), egui::Sense::hover());
    let mut line = at(ui, row);
    line.add(egui::Label::new(RichText::new("Requirements").font(semibold(13.0)).color(TEXT())));
    line.with_layout(Layout::right_to_left(Align::Center), |ui| {
        ui.add(egui::Label::new(match installed {
            Installed::Yes => RichText::new("Installed").font(semibold(12.0)).color(GREEN),
            Installed::NoExporter => RichText::new("One part missing").font(semibold(12.0)).color(ACCENT1()),
            Installed::No => RichText::new("NVIDIA GPU required").font(medium(11.5)).color(MUTED()),
        }));
    });
    if installed == Installed::NoExporter {
        ui.add_space(6.0);
        let why = "nvdiffrast, which saves the finished model, is missing. Run the setup again to add it.";
        ui.add(egui::Label::new(RichText::new(why).font(medium(11.5)).color(MUTED())).wrap());
    }
    ui.add_space(12.0);

    // Faded while a job runs: a click would start a second one.
    let run = wide_button(ui, "Setup Requirements", !state.running)
        .on_hover_text(if state.running {
            "Wait for the running job to finish"
        } else {
            "Download and install what Pixal3D needs"
        })
        .clicked();

    ui.add_space(14.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.add(egui::Label::new(RichText::new("HF token (optional)").font(medium(11.5)).color(MUTED())));
        ui.add(
            egui::Image::new(egui::include_image!("../../icons/info.svg"))
                .fit_to_exact_size(egui::vec2(14.0, 14.0))
                .tint(icon_tint(MUTED())),
        )
        .on_hover_ui(|ui| {
            ui.set_max_width(260.0);
            ui.label("Every model comes from public sources: a token is only for a gated model of your own.");
            crate::arrow_link(ui, "Manage tokens", "https://huggingface.co/settings/tokens", None);
        });
    });
    ui.add_space(6.0);
    let field = crate::emoji::TextEdit::singleline(&mut state.hf_token).password(true);
    // Kept as it's typed rather than when the box loses focus: the card can
    // close without being drawn again. (A test mustn't write over this
    // machine's own token.)
    if crate::settings::pill_field(ui, f32::INFINITY, field).changed() && !cfg!(test) {
        super::save_hf_token(&state.hf_token);
    }
    run
}

/// The chosen picture on its way to the screen: read on a thread of its own,
/// again when another is chosen or its file changes.
#[derive(Default)]
pub(super) struct Preview {
    /// The file it's of, and its stamp when it was read.
    of: Option<(PathBuf, crate::image_cache::FileStamp)>,
    checked: Option<Instant>,
    tex: Option<egui::TextureHandle>,
    /// It couldn't be read.
    failed: bool,
    rx: Option<Receiver<Option<egui::ColorImage>>>,
}

impl Preview {
    /// The longest side it's read at: the box's width on a 2x screen.
    const EDGE: u32 = 768;
    /// How often a picture on show is looked at again.
    const CHECK: Duration = Duration::from_secs(1);

    fn update(&mut self, ctx: &egui::Context, path: &Path) {
        let another = self.of.as_ref().is_none_or(|(of, _)| of != path);
        if another || self.checked.is_none_or(|at| at.elapsed() > Self::CHECK) {
            self.checked = Some(Instant::now());
            let stamp = crate::image_cache::file_stamp(path);
            if self.of.as_ref().is_none_or(|(of, was)| of != path || *was != stamp) {
                self.of = Some((path.to_path_buf(), stamp));
                self.failed = false;
                if another {
                    self.tex = None;
                }
                let (tx, rx) = mpsc::channel();
                self.rx = Some(rx);
                let (path, ctx) = (path.to_path_buf(), ctx.clone());
                std::thread::spawn(move || {
                    let read = || crate::image_cache::decode_view(&path, Self::EDGE);
                    let _ = tx.send(std::panic::catch_unwind(read).unwrap_or(None));
                    ctx.request_repaint();
                });
            }
        }
        match self.rx.as_ref().map(Receiver::try_recv) {
            Some(Ok(image)) => {
                self.failed = image.is_none();
                self.tex = image.map(|image| ctx.load_texture("pixal3d_picture", image, egui::TextureOptions::LINEAR));
                self.rx = None;
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.failed = true;
                self.rx = None;
            }
            Some(Err(mpsc::TryRecvError::Empty)) | None => {}
        }
    }
}

/// The picture box, `height` tall: the picture the model is made from, over
/// its name and Generate 3D — or, without one, where to pick it.
fn picture_box(
    ui: &mut egui::Ui,
    state: &mut Pixal3DState,
    place: &Place,
    current: Option<&Path>,
    height: f32,
) {
    const RADIUS: f32 = 22.0;
    const PAD: f32 = 12.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), height), egui::Sense::hover());
    ui.painter().rect(rect, RADIUS, well(), egui::Stroke::new(1.0_f32, hairline()), egui::StrokeKind::Inside);
    let footer = egui::Rect::from_min_max(
        egui::pos2(rect.left() + PAD, rect.bottom() - PAD - FOOTER_H),
        egui::pos2(rect.right() - PAD, rect.bottom() - PAD),
    );
    let area = egui::Rect::from_min_max(
        egui::pos2(rect.left() + PAD, rect.top() + PAD),
        egui::pos2(rect.right() - PAD, footer.top() - PAD),
    );

    let video = current.is_some_and(crate::is_video);
    let picture = current.filter(|_| !video);
    match picture {
        Some(path) => {
            state.preview.update(ui.ctx(), path);
            if let Some(tex) = &state.preview.tex {
                // The whole of it, as large as the box takes.
                let size = tex.size_vec2();
                let scale = (area.width() / size.x).min(area.height() / size.y);
                let shown = egui::Rect::from_center_size(area.center(), size * scale);
                egui::Image::new(tex).corner_radius(RADIUS as u8 - PAD as u8).paint_at(ui, shown);
            } else if state.preview.failed {
                hint(ui, area, "This picture can't be shown");
            }
        }
        None if video => hint(ui, area, "Videos can't be used: pick a picture"),
        None => hint(ui, area, "Pick a picture in the browser"),
    }

    // Generate 3D at the row's end; the picture's name has the rest of it.
    let enabled = picture.is_some() && !state.running;
    let look = PillLook::accent(13.5, enabled);
    let width = pill_width(ui, "Generate 3D", &look, true, 18.0);
    let button = egui::Rect::from_min_max(egui::pos2(footer.right() - width, footer.top()), footer.max);
    let icon = egui::include_image!("../../icons/3D.svg");
    let why_not = place.why_not();
    let clicked = pill(&mut at(ui, button), "Generate 3D", Some(icon), &look, FOOTER_H, 18.0, enabled)
        .on_hover_text(if state.running {
            "Wait for the running job to finish"
        } else if picture.is_none() {
            "Pick a picture first"
        } else if !place.ready() {
            why_not.as_str()
        } else {
            "Make a 3D model of what's in this picture"
        })
        .clicked();
    if let Some(path) = picture {
        let name = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let words = egui::Rect::from_min_max(
            egui::pos2(footer.left() + 6.0, footer.top()),
            egui::pos2(button.left() - 10.0, footer.bottom()),
        );
        named(ui, words, "Picture", &name);
        if clicked {
            if place.ready() {
                super::start_generate(state, ui.ctx(), path);
            } else {
                // (Its hover says what's needed first: a click shows where
                // that is.)
                state.show_setup = true;
            }
        }
    }
}

/// What the picture box says in place of a picture: a line under an icon, in
/// the middle of `area`.
fn hint(ui: &egui::Ui, area: egui::Rect, text: &str) {
    const ICON: f32 = 30.0;
    let ink = faint();
    let text = ui.painter().layout(text.to_string(), medium(13.0), ink, area.width());
    let top = area.center().y - (ICON + 10.0 + text.size().y) / 2.0;
    let icon = egui::Rect::from_min_size(egui::pos2(area.center().x - ICON / 2.0, top), egui::Vec2::splat(ICON));
    egui::Image::new(egui::include_image!("../../icons/image.svg")).tint(icon_tint(ink)).paint_at(ui, icon);
    ui.painter().galley(egui::pos2(area.center().x - text.size().x / 2.0, top + ICON + 10.0), text, ink);
}

/// `caption` over `value` in `rect`, as the model bar has its pickers: a
/// value too long for it is cut short, and whole on hover.
fn named(ui: &mut egui::Ui, rect: egui::Rect, caption: &str, value: &str) {
    let (caption, text, caption_h, text_h) = ui.fonts_mut(|f| {
        let mut job = egui::text::LayoutJob::simple_singleline(value.to_string(), semibold(13.0), TEXT());
        job.wrap = egui::text::TextWrapping::truncate_at_width(rect.width().max(0.0));
        (
            f.layout_no_wrap(caption.to_string(), semibold(10.5), faint()),
            f.layout_job(job),
            f.row_height(&semibold(10.5)),
            f.row_height(&semibold(13.0)),
        )
    });
    let top = rect.center().y - (caption_h + text_h) / 2.0;
    ui.painter().galley(egui::pos2(rect.left(), top), caption, faint());
    // (A label given a cut-short galley shows the whole text on hover.)
    let line = egui::Rect::from_min_size(egui::pos2(rect.left(), top + caption_h), text.size());
    at(ui, line).add(egui::Label::new(text));
}

/// The settings bar: the resolution, the quality, the mesh's size and the
/// seed, each with its value under its name. A click on one opens it over
/// the segments (`open`: the one that is), and the bar is that much taller.
fn settings_bar(ui: &mut egui::Ui, state: &mut Pixal3DState, open: Option<Setting>) {
    let row = settings_well(ui, open.map(|open| editor_room(controls_height(open))), |ui| match open {
        Some(Setting::Resolution) => resolution_editor(ui, state),
        Some(Setting::Quality) => quality_editor(ui, state),
        Some(Setting::Mesh) => mesh_editor(ui, state),
        Some(Setting::Seed) => seed_editor(
            ui,
            &mut state.randomize_seed,
            &mut state.settings.seed,
            "A new seed for each model",
            "The same seed and settings make the same model again",
        ),
        None => {}
    });
    let open_at = open.and_then(|open| SETTINGS.iter().position(|s| *s == open));
    let clicked = segments(ui, row, &[1.0, 1.05, 1.1, 1.0], open_at, |ui, i, rect, is_open| {
        segment(ui, rect, "pixal3d_setting", segment_of(state, SETTINGS[i]), is_open)
    });
    if let Some(i) = clicked {
        state.open_setting = if open_at == Some(i) { None } else { Some(SETTINGS[i]) };
    }
}

/// What `setting`'s segment says.
fn segment_of(state: &Pixal3DState, setting: Setting) -> Segment {
    let s = &state.settings;
    let (name, value, tip, hover) = match setting {
        Setting::Resolution => {
            let vram = if s.low_vram { "Low VRAM on" } else { "Low VRAM off" };
            ("Resolution", s.resolution.to_string(), "Resolution", Some(vram.to_string()))
        }
        Setting::Quality => {
            let standard = (s.structure, s.shape, s.texture) == (STRUCTURE, SHAPE, TEXTURE);
            let value = if standard { "Standard" } else { "Custom" };
            ("Quality", value.to_string(), "Quality", Some("Steps and guidance".to_string()))
        }
        Setting::Mesh => {
            let value = format!("{} · {}K", short_count(s.triangles), s.texture_size / 1024);
            ("Mesh", value, "Mesh", Some("Triangles and texture size".to_string()))
        }
        Setting::Seed => ("Seed", seed_text(state.randomize_seed, s.seed), "Seed", None),
    };
    Segment { name, value, tip, hover, icon: None }
}

/// A count of triangles, short: "1M", "250k".
fn short_count(n: i32) -> String {
    if n >= 1_000_000 { format!("{}M", n / 1_000_000) } else { format!("{}k", n / 1000) }
}

/// The Resolution setting, open: how finely the shape is worked out, and
/// whether the models share the GPU's memory or take turns in it.
fn resolution_editor(ui: &mut egui::Ui, state: &mut Pixal3DState) {
    choice_row(ui, "pixal3d_resolution", "Resolution", &mut state.settings.resolution, &[(RESOLUTIONS[0], "1024"), (RESOLUTIONS[1], "1536")]);
    let (row, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), EDITOR_ROW_H), egui::Sense::hover());
    let mut line = at(ui, row);
    line.add(egui::Label::new(RichText::new("Low VRAM").font(medium(12.5)).color(MUTED())));
    line.add(egui::Label::new(RichText::new("for 16 GB or less").font(medium(11.5)).color(faint())));
    line.with_layout(Layout::right_to_left(Align::Center), |ui| {
        crate::settings::switch(ui, &mut state.settings.low_vram)
            .on_hover_text("Loads the models one at a time: about 10-12 GB instead of 18, and slower");
    });
}

/// The Quality setting, open: the three stages, each with its steps and its
/// guidance.
fn quality_editor(ui: &mut egui::Ui, state: &mut Pixal3DState) {
    const LABEL_W: f32 = 66.0;
    const BETWEEN: f32 = 16.0;
    let (heads, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), COLUMNS_H), egui::Sense::hover());
    let width = (heads.width() - LABEL_W - BETWEEN) / 2.0;
    let column = |i: usize| heads.left() + LABEL_W + (width + BETWEEN) * i as f32;
    for (i, head) in ["Steps", "Guidance"].into_iter().enumerate() {
        let text = ui.painter().layout_no_wrap(head.to_string(), semibold(10.5), faint());
        ui.painter().galley(egui::pos2(column(i) + 2.0, heads.top()), text, faint());
    }
    let s = &mut state.settings;
    let stages: [(&str, &str, &mut Stage, Stage); 3] = [
        ("Structure", "The rough form", &mut s.structure, STRUCTURE),
        ("Shape", "The surface, in detail", &mut s.shape, SHAPE),
        ("Texture", "The colours and materials", &mut s.texture, TEXTURE),
    ];
    for (name, what, stage, default) in stages {
        let (row, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), EDITOR_ROW_H), egui::Sense::hover());
        at(ui, row)
            .add(egui::Label::new(RichText::new(name).font(medium(12.5)).color(MUTED())))
            .on_hover_text(what);
        let steps = PillSlider::new(&mut stage.steps, 1..=50).default_value(f64::from(default.steps));
        let guidance = PillSlider::new(&mut stage.guidance, 0.0..=12.0)
            .fixed_decimals(1)
            .default_value(f64::from(default.guidance));
        for (i, slider) in [steps, guidance].into_iter().enumerate() {
            let cell = egui::Rect::from_min_size(egui::pos2(column(i), row.top()), egui::vec2(width, row.height()));
            let mut ui = at(ui, cell);
            ui.spacing_mut().slider_width = f32::INFINITY;
            ui.add(slider);
        }
    }
}

/// The Mesh setting, open: how much of the model the GLB keeps.
fn mesh_editor(ui: &mut egui::Ui, state: &mut Pixal3DState) {
    let s = &mut state.settings;
    // (In thousands: a million's zeros are hard to count.)
    let mut thousands = s.triangles / 1000;
    let slider = PillSlider::new(&mut thousands, 10..=1000).step_by(10.0).suffix("k");
    slider_row(ui, Some("Triangles"), slider.default_value(f64::from(TRIANGLES / 1000)));
    s.triangles = thousands * 1000;
    choice_row(ui, "pixal3d_texture", "Texture", &mut s.texture_size, &TEXTURE_SIZES.into_iter().zip(["1K", "2K", "4K"]).collect::<Vec<_>>());
}

#[cfg(test)]
mod tests;
