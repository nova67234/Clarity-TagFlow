//! Krea 2's Depth bar, under the model bar: the picture whose pose, shapes
//! and camera the new one takes, chosen from the bar's menu, and — once there
//! is one — how closely it's followed, in the bar's other end. What depth
//! control needs is downloaded from the same menu
//! ([`crate::generate::depth_control`]).

use super::*;
use crate::generate::depth_control::{self, Ready};

/// The menu's width, the strength's share of the bar, and its card's width.
const LIST_W: f32 = 236.0;
const STRENGTH_W: f32 = 104.0;
const STRENGTH_LIST_W: f32 = 236.0;

pub(super) const CAPTION: &str = "Depth";

/// (Left to itself Krea 2 looks at whatever it draws from the front, and
/// fits that into the outline it's given.)
const SAME_VIEW: &str = "Describe the same view in the prompt: from the side, a close-up, the whole body…";

/// What Enhance tells the chat model when there's a picture to follow, which
/// it doesn't see.
pub(super) const BRIEF: &str = "\n\nThe image follows a picture the user chose, which you can't see: its pose, its \
     framing and its camera angle are set. Keep what the user says of them word for word, and add nothing about the \
     pose, the framing or the camera yourself.";

/// The bar. `current`: the browser's selected file.
pub(super) fn bar(ui: &mut egui::Ui, state: &mut GenerateState, current: Option<&Path>) {
    let (bar, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), BAR_H), egui::Sense::hover());
    ui.painter().rect(bar, BAR_H / 2.0, well(), egui::Stroke::new(1.0_f32, hairline()), egui::StrokeKind::Inside);
    let mut inner = bar.shrink(INSET);
    if state.imported_workflow.is_some() {
        let tip = "The imported workflow is run as it is. Clear it in the + menu to follow a picture's depth";
        return unavailable(ui, inner, CAPTION, "Not with an imported workflow", tip);
    }
    if state.depth_picture.is_some() {
        let (left, right) = inner.split_left_right_at_x(inner.right() - STRENGTH_W);
        ui.painter().line_segment(
            [egui::pos2(left.right() - 2.5, inner.top() + 9.0), egui::pos2(left.right() - 2.5, inner.bottom() - 9.0)],
            egui::Stroke::new(1.0_f32, hairline()),
        );
        inner = left.with_max_x(left.right() - 5.0);
        strength(ui, state, bar, right);
    }
    picture(ui, state, bar, inner, current);
}

/// A picker of the bar's with its menu, which hangs from the whole `bar` at
/// the picker's own end.
fn with_menu(
    resp: egui::Response,
    id: egui::Id,
    bar: egui::Rect,
    align: egui::RectAlign,
    width: f32,
    menu: impl FnOnce(&mut egui::Ui),
) {
    let mut anchor = resp;
    anchor.rect = bar;
    anchor.interact_rect = bar;
    egui::Popup::menu(&anchor)
        .id(id)
        .align(align)
        .gap(6.0)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .frame(crate::settings::dropdown_frame())
        .show(|ui| {
            ui.set_width(width);
            ui.spacing_mut().item_spacing.y = 3.0;
            menu(ui);
        });
}

/// The picture to follow.
fn picture(ui: &mut egui::Ui, state: &mut GenerateState, bar: egui::Rect, rect: egui::Rect, current: Option<&Path>) {
    let id = egui::Id::new("t2i_depth");
    let chosen = state.depth_picture.clone();
    let value = match &chosen {
        Some(path) => path.file_name().map_or_else(|| "Picture".to_string(), |n| n.to_string_lossy().into_owned()),
        None => "None".to_string(),
    };
    let open = egui::Popup::is_id_open(ui.ctx(), id);
    let mut resp = picker(ui, rect, id, CAPTION, &value, None, open);
    if chosen.is_none() {
        resp = resp.on_hover_text("A picture to take the pose, the shapes and the camera from. The prompt says what they become");
    }
    with_menu(resp, id, bar, egui::RectAlign::BOTTOM_START, LIST_W, |ui| {
        match depth_control::ready(state) {
            Ready::Yes => {
                if let Some(selected) = current.filter(|p| crate::is_image(p)) {
                    let is_it = chosen.as_deref() == Some(selected);
                    if crate::settings::dropdown_option(ui, "Use the selected picture", None, None, is_it).clicked() {
                        follow(state, selected.to_path_buf());
                        ui.close();
                    }
                }
                if crate::settings::dropdown_option(ui, "Choose a picture…", None, None, false).clicked() {
                    // (Closed first: the file dialog holds this frame up.)
                    ui.close();
                    if let Some(path) = video::pick_picture(crate::IMAGE_EXTENSIONS) {
                        follow(state, path);
                    }
                }
                note(ui, SAME_VIEW);
            }
            Ready::Download(mb) => {
                note(ui, "Gives a new picture the pose, the shapes and the camera of one you choose. It's one download.");
                if state.running {
                    note(ui, &format!("{} is busy: {}", state.family.title(), state.status));
                } else if crate::settings::dropdown_option(ui, &format!("Download · {mb} MB"), None, None, false).clicked() {
                    depth_control::start_download(state, ui.ctx());
                    ui.close();
                }
            }
            Ready::No(why) => note(ui, &why),
        }
        if chosen.is_some() && crate::settings::dropdown_option(ui, "Remove", None, None, false).clicked() {
            state.depth_picture = None;
            ui.close();
        }
    });
}

/// A line or two of words in the menu, in line with its options.
fn note(ui: &mut egui::Ui, text: &str) {
    egui::Frame::new().inner_margin(Margin { left: 11, right: 11, top: 6, bottom: 5 }).show(ui, |ui| {
        // (A menu stretches its rows to its width: words would be spread out.)
        ui.with_layout(Layout::top_down(Align::Min), |ui| {
            ui.add(egui::Label::new(RichText::new(text).font(medium(12.0)).color(MUTED())).wrap());
        });
    });
}

/// How closely it's followed.
fn strength(ui: &mut egui::Ui, state: &mut GenerateState, bar: egui::Rect, rect: egui::Rect) {
    let id = egui::Id::new("t2i_depth_strength");
    let open = egui::Popup::is_id_open(ui.ctx(), id);
    let resp = picker(ui, rect, id, "Strength", &format!("{:.2}", state.depth_strength), None, open);
    with_menu(resp, id, bar, egui::RectAlign::BOTTOM_END, STRENGTH_LIST_W, |ui| {
        egui::Frame::new().inner_margin(Margin::symmetric(8, 0)).show(ui, |ui| {
            let range = 0.1..=depth_control::STRENGTH_MAX;
            let slider = PillSlider::new(&mut state.depth_strength, range).step_by(0.05).fixed_decimals(2);
            slider_row(ui, None, slider.default_value(f64::from(depth_control::STRENGTH)));
        });
        note(ui, "Lower leaves the prompt more of a say. Over 1 keeps closer to the picture, and can look rougher.");
    });
}

/// Follow `picture`, in the shape closest to its own.
fn follow(state: &mut GenerateState, picture: PathBuf) {
    if let Some(size) = crate::image_cache::oriented_dimensions(&picture) {
        (state.width, state.height) = aspect_dims(state.family, shape_of(size), state.size);
    }
    state.depth_picture = Some(picture);
}

/// The shape closest to a picture's own, in [`aspect_idx`]'s order.
fn shape_of((width, height): (u32, u32)) -> usize {
    // (Where a picture is as far from square as it is from the 3:2 ones.)
    const WIDE: f32 = 1.21;
    let ratio = width as f32 / height.max(1) as f32;
    if ratio > WIDE {
        1
    } else if ratio < 1.0 / WIDE {
        2
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_keeps_about_its_shape() {
        for (size, shape) in
            [((512, 512), 0), ((1000, 900), 0), ((1600, 1200), 1), ((1920, 1080), 1), ((1200, 1600), 2), ((1, 0), 0), ((832, 1216), 2)]
        {
            assert_eq!(shape_of(size), shape, "{size:?}");
        }
    }
}
