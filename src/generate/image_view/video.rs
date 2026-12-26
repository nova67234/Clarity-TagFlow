//! Text to Video's own parts of the view (the video Directors: LTX, Wan and
//! MiniMax):
//!
//! - the frames bar, under the model bar: the picture the clip starts from
//!   (image-to-video; none: text-to-video) and the one it ends on, each
//!   chosen from its half's menu. Not every model ends on a picture: where
//!   the chosen one can't, that half says so instead of taking one that
//!   would be ignored;
//! - the Length setting: the clip's frames, on the lengths the model
//!   renders, and its frame rate where the model leaves that open — shown in
//!   the settings bar as the seconds they come to;
//! - the brief Enhance gives the chat model, to write an idea out as the
//!   long, motion-first prompt video models read best.

use super::*;

/// One of the frames bar's two pictures.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Frame {
    First,
    Last,
}

impl Frame {
    fn caption(self) -> &'static str {
        match self {
            Frame::First => "First frame",
            Frame::Last => "Last frame",
        }
    }

    fn of(self, state: &mut GenerateState) -> &mut Option<PathBuf> {
        match self {
            Frame::First => &mut state.first_frame,
            Frame::Last => &mut state.last_frame,
        }
    }
}

/// A frame's menu is this wide.
const FRAME_LIST_W: f32 = 212.0;

/// The pictures ComfyUI's image loader reads: what a frame can be.
const FRAME_EXTS: [&str; 5] = ["png", "jpg", "jpeg", "webp", "bmp"];

fn usable(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| FRAME_EXTS.iter().any(|ok| e.eq_ignore_ascii_case(ok)))
}

/// The frames bar: one sunk pill holding the first frame and the last, each
/// with its menu — the picture selected in the browser, one chosen from
/// disk, or none. `current`: the browser's selected file.
pub(super) fn frames_bar(ui: &mut egui::Ui, state: &mut GenerateState, current: Option<&Path>) {
    let (bar, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), BAR_H), egui::Sense::hover());
    ui.painter().rect(bar, BAR_H / 2.0, well(), egui::Stroke::new(1.0_f32, hairline()), egui::StrokeKind::Inside);
    let inner = bar.shrink(INSET);
    let half = (inner.width() - 5.0) / 2.0;
    let first = egui::Rect::from_min_size(inner.min, egui::vec2(half, inner.height()));
    let last = egui::Rect::from_min_max(egui::pos2(first.right() + 5.0, inner.top()), inner.max);
    let x = first.right() + 2.5;
    ui.painter().line_segment(
        [egui::pos2(x, inner.top() + 9.0), egui::pos2(x, inner.bottom() - 9.0)],
        egui::Stroke::new(1.0_f32, hairline()),
    );

    let takes_last = takes_last_frame(state.family, state.checkpoint.as_deref());
    for (frame, rect) in [(Frame::First, first), (Frame::Last, last)] {
        if frame == Frame::Last && !takes_last {
            unavailable(ui, rect, state.family);
            continue;
        }
        let id = egui::Id::new(("t2v_frame", state.family.title(), frame.caption()));
        let chosen = frame.of(state).clone();
        let value = match &chosen {
            Some(path) => path.file_name().map_or_else(|| "Picture".to_string(), |n| n.to_string_lossy().into_owned()),
            None => "None".to_string(),
        };
        let open = egui::Popup::is_id_open(ui.ctx(), id);
        let mut resp = picker(ui, rect, id, frame.caption(), &value, None, open);
        if chosen.is_none() {
            resp = resp.on_hover_text(match frame {
                Frame::First => "A picture the clip starts from. Without one, the clip is made from the prompt alone",
                Frame::Last => "A picture the clip ends on, with or without a first frame",
            });
        }
        // (The menu hangs from the whole bar, at its own half's end.)
        let mut anchor = resp;
        anchor.rect = bar;
        anchor.interact_rect = bar;
        let align = if frame == Frame::First { egui::RectAlign::BOTTOM_START } else { egui::RectAlign::BOTTOM_END };
        egui::Popup::menu(&anchor)
            .id(id)
            .align(align)
            .gap(6.0)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .frame(crate::settings::dropdown_frame())
            .show(|ui| {
                ui.set_width(FRAME_LIST_W);
                ui.spacing_mut().item_spacing.y = 3.0;
                if let Some(selected) = current.filter(|p| !crate::is_video(p) && usable(p)) {
                    let is_it = chosen.as_deref() == Some(selected);
                    if crate::settings::dropdown_option(ui, "Use the selected picture", None, None, is_it).clicked() {
                        *frame.of(state) = Some(selected.to_path_buf());
                        ui.close();
                    }
                }
                if crate::settings::dropdown_option(ui, "Choose a picture…", None, None, false).clicked() {
                    // (Closed first: the file dialog holds this frame up.)
                    ui.close();
                    if let Some(path) = pick_picture() {
                        *frame.of(state) = Some(path);
                    }
                }
                if chosen.is_some() && crate::settings::dropdown_option(ui, "Remove", None, None, false).clicked() {
                    *frame.of(state) = None;
                    ui.close();
                }
            });
    }
}

/// The last frame's half for a model that can't end on a picture: it says
/// so, and why is on its hover.
fn unavailable(ui: &mut egui::Ui, rect: egui::Rect, family: GenFamily) {
    let resp = ui.interact(rect, egui::Id::new(("t2v_no_last", family.title())), egui::Sense::hover()).on_hover_text(
        "Wan 2.2 5B starts from a picture but can't end on one. A Wan 14B model picked from the Model list takes both",
    );
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Label, false, "Last frame: not for this model"));
    if !ui.is_rect_visible(rect) {
        return;
    }
    let ink = faint().gamma_multiply(0.7);
    let left = rect.left() + 14.0;
    let (caption, text, caption_h, text_h) = ui.fonts_mut(|f| {
        (
            f.layout_no_wrap(Frame::Last.caption().to_string(), semibold(10.5), ink),
            f.layout_no_wrap("Not for this model".to_string(), semibold(13.0), ink),
            f.row_height(&semibold(10.5)),
            f.row_height(&semibold(13.0)),
        )
    });
    let top = rect.center().y - (caption_h + text_h) / 2.0;
    ui.painter().galley(egui::pos2(left, top), caption, ink);
    ui.painter().galley(egui::pos2(left, top + caption_h), text, ink);
}

/// Ask for a picture on disk.
#[cfg(not(test))]
fn pick_picture() -> Option<PathBuf> {
    rfd::FileDialog::new().add_filter("Pictures", &FRAME_EXTS).pick_file()
}

/// (A test has no file dialog: it sets out what would have been picked.)
#[cfg(test)]
fn pick_picture() -> Option<PathBuf> {
    PICKED_FOR_TEST.take()
}

#[cfg(test)]
thread_local! {
    /// What the file dialog hands back, in a test.
    pub(super) static PICKED_FOR_TEST: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

/// The frame rate the clip plays at: the model's own, or the one set.
fn fps_of(state: &GenerateState) -> i32 {
    state.family.fixed_fps().unwrap_or(state.fps).max(1)
}

/// The clip's length as its segment shows it: the seconds its frames come
/// to ("3.0 s").
pub(super) fn length_text(state: &GenerateState) -> String {
    format!("{:.1} s", state.frames as f32 / fps_of(state) as f32)
}

/// The same as frames, for the segment's hover.
pub(super) fn length_hover(state: &GenerateState) -> String {
    format!("{} frames at {} fps", state.frames, fps_of(state))
}

/// The Length setting, open: the frames — on the lengths the model renders —
/// and the frame rate, where the model leaves it open (MiniMax H3's is its
/// own, the clock its sound is made to).
pub(super) fn length_editor(ui: &mut egui::Ui, state: &mut GenerateState) {
    let (first, step, last) = state.family.frame_grid();
    let mut frames = state.family.snap_frames(state.frames);
    slider_row(
        ui,
        Some("Frames"),
        PillSlider::new(&mut frames, first..=last).step_by(f64::from(step)).default_value(f64::from(default_frames(state.family))),
    );
    state.frames = frames;
    if state.family.fixed_fps().is_none() {
        slider_row(ui, Some("FPS"), PillSlider::new(&mut state.fps, 8..=30).default_value(f64::from(DEFAULT_FPS)));
    }
}

/// The chosen model makes the clip's sound too, so a prompt should say what
/// is heard.
fn makes_sound(state: &GenerateState) -> bool {
    state.family == GenFamily::MiniMax || (state.model == GenModel::Ltx2Distilled && state.checkpoint.is_none())
}

/// What the chat model answers the brief with.
pub(super) const ACK: &str = "Understood. I'll reply with only the video prompt.";

/// The brief Enhance gives the chat model: how to write an idea out as a
/// prompt for the video model chosen — what it shows, how it moves, what the
/// camera does and, for a model that makes sound, what is heard. The frames
/// chosen are said (the chat model doesn't see them).
pub(super) fn brief(state: &GenerateState) -> String {
    let mut brief = String::from(
        "[Video prompt writer]\n\
         You write prompts for a video generation model. It reads natural, descriptive English prose — never \
         write tag lists.\n\n\
         Write one paragraph of 80 to 160 words, in the present tense, in the order things happen:\n\
         - the subject and the setting, concretely: who or what, where, the light;\n\
         - the action, step by step: what moves, how, and what has changed by the end of the clip;\n\
         - the camera: where it is and how it moves (locked off, a slow push in, a pan, a tracking shot, \
         handheld);\n\
         - the look: film or animation style, colour, depth of field.\n",
    );
    if makes_sound(state) {
        brief.push_str(
            "- the sound: this model makes the clip's soundtrack too, so say what is heard — the ambience, the \
             effects, any music — and write a spoken line in quotation marks, after who says it.\n",
        );
    }
    brief.push('\n');
    if state.first_frame.is_some() {
        brief.push_str(
            "The clip starts from a picture the user chose, which you can't see: don't invent another subject or \
             setting. Write how what is there moves, and what the camera does.\n",
        );
    }
    if state.last_frame.is_some() && takes_last_frame(state.family, state.checkpoint.as_deref()) {
        brief.push_str("The clip ends on a second picture the user chose: write the change that leads to it.\n");
    }
    brief.push_str(
        "The clip is a few seconds long: one continuous shot, not a story with cuts. Keep everything the user asks \
         for. No title, no list, no commentary: reply with only the prompt.",
    );
    brief
}
