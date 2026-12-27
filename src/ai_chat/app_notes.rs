//! Under a reply of a character in Advanced mode: the prompt for Krea 2 it
//! wrote, the settings it changed and the regular memories it added and
//! removed, each with an Undo — or an Apply or Allow, for the ones that
//! wait for the user (src/roleplay/advanced.rs). A click on those only asks:
//! main.rs has it carried out.

use crate::llm::LlmState;
use crate::roleplay::advanced::{self, Change, ChangeState, Click};
use crate::roleplay::regular::{Ask, Note, State};
use crate::scan::Pill;
use crate::theme::{ACCENT1, MUTED};
use eframe::egui;

const RED: egui::Color32 = egui::Color32::from_rgb(210, 70, 70);

/// Regular memories listed under a reply until the rest are asked for: there
/// can be any number of them.
const LISTED: usize = 6;

/// The notes under message `index` of the chat `chat_id`.
pub(crate) fn show(ui: &mut egui::Ui, llm: &mut LlmState, chat_id: u64, index: usize) {
    let Some(did) = llm.msg_mut(chat_id, index).map(|m| m.advanced.clone()) else { return };
    // One thing at a time: a click mid-reply would change what the reply
    // was told.
    let free = !llm.running;
    let mut clicked = None;
    if let Some(text) = &did.prompt
        && prompt(ui, text, true)
    {
        llm.to_image = Some(text.clone());
    }
    if !did.changes.is_empty() {
        card(ui, |ui| {
            for (i, c) in did.changes.iter().enumerate() {
                clicked = change(ui, i, c, free).or(clicked);
            }
        });
    }
    if !did.memories.is_empty() {
        card(ui, |ui| clicked = memories(ui, (chat_id, index), &did.memories, free).or(clicked));
    }
    if did.cut_short {
        let why = "Nothing was changed: the reply was cut short.";
        super::quiet_note(ui, egui::include_image!("../../icons/warning.svg"), MUTED(), why);
    }
    if let Some(click) = clicked {
        llm.advanced.click(chat_id, index, click);
        ui.ctx().request_repaint();
    }
}

/// The quiet card the notes of one kind share.
fn card(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(ACCENT1().gamma_multiply(0.07))
        .stroke(egui::Stroke::new(1.0_f32, ACCENT1().gamma_multiply(0.35)))
        .corner_radius(egui::CornerRadius::same(12))
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width().min(560.0));
            ui.spacing_mut().item_spacing.y = 6.0;
            add(ui);
        });
}

/// One line of a card: an icon, the words, and room for `buttons` (points)
/// at its end. The buttons keep their room; the words wrap.
fn row(
    ui: &mut egui::Ui,
    icon: egui::ImageSource<'_>,
    (text, ink): (String, egui::Color32),
    hover: Option<String>,
    buttons: f32,
    add: impl FnOnce(&mut egui::Ui),
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.add(egui::Image::new(icon).fit_to_exact_size(egui::vec2(14.0, 14.0)).tint(ACCENT1()));
        let room = (ui.available_width() - buttons).max(60.0);
        ui.allocate_ui_with_layout(egui::vec2(room, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
            let said = ui.add(egui::Label::new(egui::RichText::new(text).color(ink).size(12.5)).wrap());
            if let Some(hover) = hover {
                said.on_hover_text(hover);
            }
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), add);
    });
}

/// A small pill of a button, as Tag images' Undo.
fn button(ui: &mut egui::Ui, text: &str, enabled: bool, tip: &str) -> bool {
    let button = egui::Button::new(egui::RichText::new(text).size(12.0)).corner_radius(crate::PILL);
    ui.add_enabled(enabled, button).on_hover_text(tip).clicked()
}

/// The prompt a reply is writing, as far as it has come.
pub(crate) fn prompt_coming(ui: &mut egui::Ui, body: &str) {
    if let Some(text) = advanced::take_out(body).1.prompt {
        ui.add_space(4.0);
        prompt(ui, &text, false);
    }
}

/// A prompt for Krea 2, to read and copy. True when the user takes it to
/// Text to Image, once it's `done`.
fn prompt(ui: &mut egui::Ui, text: &str, done: bool) -> bool {
    let mut taken = false;
    card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let icon = egui::include_image!("../../icons/image.svg");
            ui.add(egui::Image::new(icon).fit_to_exact_size(egui::vec2(14.0, 14.0)).tint(ACCENT1()));
            ui.label(egui::RichText::new("Krea 2 prompt").color(MUTED()).size(11.5));
        });
        let words = egui::RichText::new(text).color(super::chat_text()).size(13.5);
        ui.add(egui::Label::new(words).wrap().selectable(true));
        if !done {
            return;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            // (Text to Image isn't in the macOS build.)
            if cfg!(not(target_os = "macos")) {
                let tip = "Put this prompt in Text to Image, on Krea 2, and open it. That leaves the chat and frees \
                           its model, so Krea 2 has the graphics card.";
                taken = crate::scan::pill(ui, super::TO_IMAGE, Pill::Outline, None, true).on_hover_text(tip).clicked();
            }
            let copy = egui::include_image!("../../icons/copy.svg");
            if super::msg_icon_button(ui, copy, 15.0, "Copy the prompt", true).clicked() {
                ui.ctx().copy_text(text.to_string());
            }
        });
    });
    taken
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
    let buttons = match c.state {
        ChangeState::Done { .. } => 58.0,
        ChangeState::Asking => 128.0,
        _ => 0.0,
    };
    let long = matches!(c.state, ChangeState::Done { .. } | ChangeState::Asking) && c.from.len().max(c.to.len()) > 48;
    let hover = long.then(|| format!("From: {}\nTo: {}", c.from, c.to));
    let icon = egui::include_image!("../../icons/settings.svg");
    row(ui, icon, line(c), hover, buttons, |ui| match c.state {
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
    click
}

/// The regular memories a reply added and removed: a line for each, and with
/// more than one, buttons for all of them.
fn memories(ui: &mut egui::Ui, reply: (u64, usize), notes: &[Note], free: bool) -> Option<Click> {
    let mut click = None;
    let count = |done: bool| {
        notes.iter().filter(|n| if done { matches!(n.state, State::Done { .. }) } else { n.state == State::Asking }).count()
    };
    let (asking, done) = (count(false), count(true));
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.label(egui::RichText::new("Your regular memories").color(MUTED()).size(11.5));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if asking > 1 {
                if button(ui, "Allow all", free, "Add and remove everything listed here") {
                    click = Some(Click::AllowMemory(None));
                }
                if button(ui, "None", free, "Leave your regular memories as they are") {
                    click = Some(Click::DeclineMemory(None));
                }
            } else if done > 1 && button(ui, "Undo all", free, "Put your regular memories back the way they were") {
                click = Some(Click::UndoMemory(None));
            }
        });
    });
    let id = ui.id().with(("regular_memories", reply));
    let mut all = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false);
    // (Hiding a single one would take the line it saves.)
    let listed = if all || notes.len() <= LISTED + 1 { notes.len() } else { LISTED };
    for (i, n) in notes.iter().enumerate().take(listed) {
        click = memory(ui, i, n, free).or(click);
    }
    if notes.len() > LISTED + 1 {
        let text = if all { "Show fewer".to_string() } else { format!("Show {} more", notes.len() - listed) };
        if button(ui, &text, true, "What else this reply did with your regular memories") {
            all = !all;
            ui.data_mut(|d| d.insert_temp(id, all));
        }
    }
    click
}

/// What a regular memory's line says, and its ink.
fn memory_line(n: &Note) -> (String, egui::Color32) {
    let ink = super::chat_text();
    let title = n.ask.title();
    let (text, muted) = match &n.ask {
        Ask::Add { topic, title: _, text } => {
            // (A title made from the details' first words says nothing more.)
            let what = match text.starts_with(title.trim_end_matches('…')) {
                true => crate::memory::cut(text, 140),
                false => format!("{title} — {}", crate::memory::cut(text, 140)),
            };
            let anew = !n.was.is_empty();
            match &n.state {
                State::Done { .. } if anew => (format!("Changed in {topic}: {what}"), false),
                State::Done { .. } => (format!("Added to {topic}: {what}"), false),
                State::Asking if anew => (format!("Change in {topic}: {what}"), false),
                State::Asking => (format!("Add to {topic}: {what}"), false),
                State::Already => (format!("Remembered already: {what}"), true),
                State::Declined if anew => (format!("Left as it was: {title}"), true),
                State::Declined => (format!("Not added: {title}"), true),
                State::Undone if anew => (format!("Back to what it was: {title}"), true),
                State::Undone => (format!("Taken out again: {title}"), true),
                State::Refused(why) => return (format!("{title} wasn't added: {why}"), RED),
            }
        }
        Ask::Remove { topic, title: named } => {
            let what = match n.was.len() {
                0 | 1 if named != "all" => format!("from {topic}: {title}"),
                1 => format!("everything in {topic} (1 memory)"),
                many => format!("everything in {topic} ({many} memories)"),
            };
            match &n.state {
                State::Done { .. } => (format!("Removed {what}"), false),
                State::Asking => (format!("Remove {what}"), false),
                State::Already => (format!("Gone already: {title}"), true),
                State::Declined => (format!("Kept: {title}"), true),
                State::Undone => (format!("Put back: {title}"), true),
                State::Refused(why) => return (format!("{title} wasn't removed: {why}"), RED),
            }
        }
    };
    (text, if muted { MUTED() } else { ink })
}

/// All of what a line only names: the whole details, and what was there.
fn memory_hover(n: &Note) -> Option<String> {
    let was = |most: usize| {
        let mut lines: Vec<String> = n.was.iter().take(most).map(|(_, m)| format!("{}: {}", m.title, m.text)).collect();
        if n.was.len() > most {
            lines.push(format!("…and {} more", n.was.len() - most));
        }
        lines.join("\n")
    };
    match &n.ask {
        Ask::Add { text, .. } if n.was.is_empty() => (text.chars().count() > 140).then(|| text.clone()),
        Ask::Add { text, .. } => Some(format!("Before: {}\nNow: {text}", n.was[0].1.text)),
        Ask::Remove { .. } => (!n.was.is_empty()).then(|| was(12)),
    }
}

fn memory(ui: &mut egui::Ui, i: usize, n: &Note, free: bool) -> Option<Click> {
    let mut click = None;
    let buttons = match n.state {
        State::Done { .. } => 58.0,
        State::Asking => 128.0,
        _ => 0.0,
    };
    let icon = egui::include_image!("../../icons/ai-brain.svg");
    row(ui, icon, memory_line(n), memory_hover(n), buttons, |ui| match n.state {
        State::Done { .. } if button(ui, "Undo", free, "Put your regular memories back the way they were") => {
            click = Some(Click::UndoMemory(Some(i)));
        }
        State::Asking => {
            if button(ui, "Allow", free, "Do this to your regular memories") {
                click = Some(Click::AllowMemory(Some(i)));
            }
            if button(ui, "Not now", free, "Leave your regular memories as they are") {
                click = Some(Click::DeclineMemory(Some(i)));
            }
        }
        _ => {}
    });
    click
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{ChatMsg, ChatRole};
    use crate::roleplay::advanced::Did;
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
            asked_app: String::new(),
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

    /// Regular memories wait for Allow, one by one or all at once, and can be
    /// undone the same way; a long list is cut short until it's asked for.
    #[test]
    fn memories_are_allowed_and_undone_by_a_click() {
        let _root = crate::memory::scratch_root("app_notes");
        let add = |i: usize| Note {
            ask: Ask::Add { topic: "Pets".into(), title: format!("Cat {i}"), text: "Sleeps all day on the warm keyboard. ".repeat(8) },
            was: Vec::new(),
            state: State::Asking,
        };
        let mut rig = chat(Did { memories: (0..20).map(add).collect(), ..Default::default() });
        rig.screen.y = 3000.0;
        rig.idle();
        let kept = |rig: &Rig<Chat>| rig.state.llm.memory.topics.iter().map(|t| t.memories.len()).sum::<usize>();
        assert!(rig.state.used.width() <= 420.5, "{} wide", rig.state.used.width());
        assert_eq!((rig.texts("Allow").len(), rig.texts("Show 14 more").len()), (LISTED, 1));
        let second = rig.texts("Allow")[1].center();
        rig.click(second);
        rig.idle();
        assert_eq!((kept(&rig), rig.texts("Allow").len(), rig.texts("Undo").len()), (1, LISTED - 1, 1));
        let not_now = rig.texts("Not now")[0].center();
        rig.click(not_now);
        rig.idle();
        assert_eq!((kept(&rig), rig.texts("Not added: Cat 0").len()), (1, 1));
        // All that still wait — not the one that was turned down.
        let every = rig.texts("Allow all")[0].center();
        rig.click(every);
        rig.idle();
        assert_eq!((kept(&rig), rig.texts("Allow").len(), rig.texts("Undo all").len()), (19, 0, 1));
        let more = rig.texts("Show 14 more")[0].center();
        rig.click(more);
        rig.idle();
        assert_eq!((rig.texts("Undo").len(), rig.texts("Show fewer").len()), (19, 1));
        let every = rig.texts("Undo all")[0].center();
        rig.click(every);
        rig.idle();
        assert_eq!((kept(&rig), rig.texts("Undo").len()), (0, 0));
    }

    /// A prompt for Krea 2 is there to read, and its button takes it to Text
    /// to Image — and nothing else does.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn a_prompt_is_taken_to_text_to_image_by_a_click() {
        let text = "A red fox stands in deep snow at the edge of a pine forest, its breath steaming in the cold. ".repeat(4);
        let mut rig = chat(Did { prompt: Some(text.clone()), ..Default::default() });
        rig.screen.y = 900.0;
        rig.idle();
        assert!(rig.state.used.width() <= 420.5, "{} wide", rig.state.used.width());
        assert_eq!((rig.texts("Krea 2 prompt").len(), rig.texts(&text).len()), (1, 1));
        let words = rig.texts(&text)[0].center();
        rig.click(words);
        rig.idle();
        assert!(rig.state.llm.to_image.is_none());
        let button = rig.texts(crate::ai_chat::TO_IMAGE)[0];
        assert!(button.top() > rig.texts(&text)[0].bottom() && button.right() <= 420.0, "{button:?}");
        rig.click(button.center());
        assert_eq!(rig.state.llm.to_image.as_deref(), Some(text.as_str()));
    }
}
