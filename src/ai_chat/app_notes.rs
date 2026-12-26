//! Under a reply of a character in Advanced mode: how far the picture it's
//! making has come, and the settings it changed, each with an Undo — or an
//! Apply, for the ones the user has to allow (src/roleplay/advanced.rs).
//! A click only asks: main.rs has it carried out.

use crate::llm::LlmState;
use crate::roleplay::advanced::{Change, ChangeState, Click, Picture, PictureState};
use crate::theme::{ACCENT1, MUTED};
use eframe::egui;

const RED: egui::Color32 = egui::Color32::from_rgb(210, 70, 70);

/// The notes under message `index` of the chat `chat_id`.
pub(crate) fn show(ui: &mut egui::Ui, llm: &mut LlmState, chat_id: u64, index: usize) {
    let Some(did) = llm.msg_mut(chat_id, index).map(|m| m.advanced.clone()) else { return };
    // One thing at a time: a click mid-reply would change what the reply
    // was told.
    let free = !llm.running;
    let mut clicked = None;
    if let Some(p) = &did.picture {
        clicked = picture(ui, p, llm.advanced.send_after);
    }
    if !did.changes.is_empty() {
        egui::Frame::new()
            .fill(ACCENT1().gamma_multiply(0.07))
            .stroke(egui::Stroke::new(1.0_f32, ACCENT1().gamma_multiply(0.35)))
            .corner_radius(egui::CornerRadius::same(12))
            .inner_margin(egui::Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width().min(560.0));
                ui.spacing_mut().item_spacing.y = 6.0;
                for (i, c) in did.changes.iter().enumerate() {
                    clicked = change(ui, i, c, free).or(clicked);
                }
            });
    }
    if did.cut_short {
        let why = "Nothing was made or changed: the reply was cut short.";
        super::quiet_note(ui, egui::include_image!("../../icons/warning.svg"), MUTED(), why);
    }
    if let Some(click) = clicked {
        llm.advanced.click(chat_id, index, click);
        ui.ctx().request_repaint();
    }
}

/// A small pill of a button, as Tag images' Undo.
fn button(ui: &mut egui::Ui, text: &str, enabled: bool, tip: &str) -> bool {
    let button = egui::Button::new(egui::RichText::new(text).size(12.0)).corner_radius(crate::PILL);
    ui.add_enabled(enabled, button).on_hover_text(tip).clicked()
}

fn picture(ui: &mut egui::Ui, p: &Picture, message_waits: bool) -> Option<Click> {
    let again = "Make this picture with the same prompt";
    match &p.state {
        PictureState::Waiting | PictureState::Making(_) => {
            let mut stop = false;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.add(egui::Spinner::new().size(13.0).color(MUTED()));
                let mut line = match &p.state {
                    PictureState::Making(doing) if !doing.is_empty() => format!("Making the picture · {doing}"),
                    PictureState::Making(_) => "Making the picture…".to_string(),
                    _ => "The picture is waiting for Krea 2…".to_string(),
                };
                if message_waits {
                    line.push_str(" · your message goes when it's done");
                }
                // (The button keeps its room at the row's end.)
                let room = (ui.available_width() - 64.0).max(60.0);
                ui.allocate_ui_with_layout(egui::vec2(room, 0.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(egui::Label::new(egui::RichText::new(line).color(MUTED()).size(12.0)).truncate()).on_hover_text(&p.prompt);
                });
                stop = button(ui, "Stop", true, "Stop making this picture");
            });
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
            stop.then_some(Click::StopPicture)
        }
        PictureState::Ready(_) => {
            ui.scope(|ui| {
                super::quiet_note(ui, egui::include_image!("../../icons/image.svg"), ACCENT1(), "Made with Krea 2");
            })
            .response
            .on_hover_text(&p.prompt);
            None
        }
        PictureState::Failed(why) => retry(ui, &format!("Couldn't make the picture: {why}"), RED, again),
        PictureState::Stopped => retry(ui, "The picture was stopped", MUTED(), again),
    }
}

/// Why there's no picture, and a button to try again.
fn retry(ui: &mut egui::Ui, why: &str, ink: egui::Color32, tip: &str) -> Option<Click> {
    ui.scope(|ui| {
        ui.set_max_width(ui.available_width().min(560.0));
        ui.add(egui::Label::new(egui::RichText::new(why).color(ink).size(12.0)).wrap());
    });
    button(ui, "Try again", true, tip).then_some(Click::PictureAgain)
}

/// What a change's line says, and its ink.
fn line(c: &Change) -> (String, egui::Color32) {
    let ink = super::chat_text();
    // (A long value — a voice, a blacklist — by its start: the hover has all
    // of it.)
    let short = |v: &str| match v.char_indices().nth(48) {
        Some((cut, _)) => format!("{}…", &v[..cut]),
        None if v.is_empty() => "nothing".to_string(),
        None => v.to_string(),
    };
    let (label, from, to) = (&c.label, short(&c.from), short(&c.to));
    match &c.state {
        ChangeState::Done { .. } => (format!("{label}: {from} → {to}"), ink),
        ChangeState::Already => (format!("{label} is already {to}"), MUTED()),
        ChangeState::Asking => (format!("Change {label} from {from} to {to}?"), ink),
        ChangeState::Declined => (format!("{label} left at {from}"), MUTED()),
        ChangeState::Undone => (format!("{label}: back to {from}"), MUTED()),
        ChangeState::Refused(why) => (format!("{label} wasn't changed: {why}"), RED),
    }
}

fn change(ui: &mut egui::Ui, i: usize, c: &Change, free: bool) -> Option<Click> {
    let mut click = None;
    let (text, ink) = line(c);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.add(
            egui::Image::new(egui::include_image!("../../icons/settings.svg"))
                .fit_to_exact_size(egui::vec2(14.0, 14.0))
                .tint(ACCENT1()),
        );
        // The buttons keep their room at the row's end; the words wrap.
        let buttons = match c.state {
            ChangeState::Done { .. } => 58.0,
            ChangeState::Asking => 128.0,
            _ => 0.0,
        };
        let room = (ui.available_width() - buttons).max(60.0);
        ui.allocate_ui_with_layout(egui::vec2(room, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
            let said = ui.add(egui::Label::new(egui::RichText::new(text).color(ink).size(12.5)).wrap());
            if matches!(c.state, ChangeState::Done { .. } | ChangeState::Asking) && c.from.len().max(c.to.len()) > 48 {
                said.on_hover_text(format!("From: {}\nTo: {}", c.from, c.to));
            }
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| match c.state {
            ChangeState::Done { .. } if button(ui, "Undo", free, "Put this setting back the way it was") => {
                click = Some(Click::Undo(i));
            }
            ChangeState::Asking => {
                if button(ui, "Apply", free, "Make this change") {
                    click = Some(Click::Allow(i));
                }
                if button(ui, "Not now", free, "Leave this setting as it is") {
                    click = Some(Click::Decline(i));
                }
            }
            _ => {}
        });
    });
    click
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{ChatMsg, ChatRole};
    use crate::roleplay::advanced::{self, Did, Shape};
    use crate::settings::Settings;
    use crate::slider::rig::Rig;

    struct Chat {
        llm: LlmState,
        settings: Settings,
        used: egui::Rect,
    }

    fn scene(ui: &mut egui::Ui, s: &mut Chat) {
        ui.set_width(420.0);
        show(ui, &mut s.llm, 0, 0);
        s.used = ui.min_rect();
        advanced::carry_out(&mut s.llm, &mut s.settings);
    }

    fn chat(did: Did) -> Rig<Chat> {
        let mut llm = LlmState::default();
        llm.chats[0].msgs.push(ChatMsg {
            role: ChatRole::Model,
            text: "Done.".into(),
            thinking: None,
            image: None,
            doc: None,
            tag_image: None,
            tag_change: None,
            goals: Vec::new(),
            growth: Vec::new(),
            did: Vec::new(),
            character: None,
            remember: false,
            picture_memory: false,
            shared_with: Vec::new(),
            research: None,
            krea_prompt: false,
            advanced: did,
        });
        let mut rig = Rig::new(Chat { llm, settings: Settings::default(), used: egui::Rect::NOTHING }, scene);
        rig.idle();
        rig
    }

    fn a_change(key: &str, label: &str, from: &str, to: &str, state: ChangeState) -> Change {
        Change { key: key.into(), label: label.into(), from: from.into(), to: to.into(), state }
    }

    /// Undo and Apply do what they say, and long values keep to the column.
    #[test]
    fn a_change_is_undone_and_allowed_by_a_click() {
        let voice = "female, young adult, moderate pitch, with a soft Scottish accent and a slow, thoughtful way of speaking";
        let mut rig = chat(Did {
            changes: vec![
                a_change("thumbnail_size", "Thumbnail size", "160", "300", ChangeState::Done { back: "160".into() }),
                a_change("confirm_delete", "Confirm before deleting", "on", "off", ChangeState::Asking),
                a_change("voice", "Voice", voice, voice, ChangeState::Done { back: voice.into() }),
                a_change("sparkle", "sparkle", "", "on", ChangeState::Refused("there's no such setting".into())),
            ],
            ..Default::default()
        });
        assert!(rig.state.used.width() <= 420.5, "{} wide", rig.state.used.width());
        rig.state.settings.thumbnail_size = 300.0;
        let undo = rig.texts("Undo");
        assert_eq!(undo.len(), 2);
        rig.click(undo[0].center());
        assert_eq!(rig.state.settings.thumbnail_size, 160.0);
        rig.idle();
        assert_eq!((rig.texts("Undo").len(), rig.texts("Thumbnail size: back to 160").len()), (1, 1));
        assert!(rig.state.settings.confirm_before_delete);
        let apply = rig.texts("Apply")[0].center();
        rig.click(apply);
        assert!(!rig.state.settings.confirm_before_delete);
        // (It can be undone now, like the rest.)
        rig.idle();
        assert_eq!((rig.texts("Undo").len(), rig.texts("Apply").len()), (2, 0));
    }

    /// A picture says how far it is, with a button to stop it — and why
    /// there is none, with one to try again.
    #[test]
    fn a_picture_says_how_far_it_is() {
        let picture = |state| Picture { id: 0, shape: Shape::Square, prompt: "A fox.".into(), state };
        let mut rig = chat(Did { picture: Some(picture(PictureState::Making("Step 3/8".into()))), ..Default::default() });
        assert_eq!((rig.texts("Making the picture · Step 3/8").len(), rig.texts("Stop").len()), (1, 1));
        advanced::set_picture(&mut rig.state.llm, 0, PictureState::Failed("out of memory".into()));
        rig.idle();
        assert_eq!(rig.texts("Couldn't make the picture: out of memory").len(), 1);
        rig.state.llm.roleplay.pictures = true;
        let again = rig.texts("Try again")[0].center();
        rig.click(again);
        assert!(rig.state.llm.advanced.picture_waits());
    }
}
