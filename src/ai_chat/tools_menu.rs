//! The input card's Tools menu: the chat's extra abilities as a grid of
//! cards, two to a row — each with its name, its switch and a few words on
//! what it is — over one panel describing the card the pointer is on. (The
//! menu used to list every description under its switch, which made it taller
//! than most windows.)

use std::sync::Arc;

use eframe::egui;

use super::{ChatMode, icon_button, mode_on, set_mode};
use crate::llm::LlmState;
use crate::roleplay::advanced::has_the_krea_switch;
use crate::settings::Settings;
use crate::theme::*;

/// The menu's content width (inside its frame): two cards wide enough for
/// the longest name ("Auto-speak replies") and its switch on one line.
const INNER_W: f32 = 400.0;
/// The frame's margin around the content.
const MARGIN: i8 = 14;
/// Space around the grid and the panel, inside the well holding them.
const WELL_PAD: i8 = 10;
/// Between the cards (both ways).
const GAP: f32 = 8.0;
const CARD_H: f32 = 64.0;
const CARD_PAD_X: f32 = 12.0;
const CARD_PAD_Y: f32 = 11.0;
/// [`crate::settings::switch`]'s size.
const SWITCH: egui::Vec2 = egui::vec2(40.0, 22.0);

/// One of the menu's tools, in the grid's order (row by row).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tool {
    Roleplay,
    AutoSpeak,
    Krea,
    TagImages,
    DetailedVision,
    WebResearch,
}

impl Tool {
    const ALL: [Tool; 6] =
        [Tool::Roleplay, Tool::AutoSpeak, Tool::Krea, Tool::TagImages, Tool::DetailedVision, Tool::WebResearch];
    /// The ones the work assistant has too, in its card's menu: the rest are
    /// ways of using the chat itself (a prompt writer, the tagging layout,
    /// researched answers with their sources).
    const ASSISTANT: [Tool; 3] = [Tool::Roleplay, Tool::AutoSpeak, Tool::DetailedVision];

    fn name(self) -> &'static str {
        match self {
            Tool::Roleplay => "Role playing",
            Tool::AutoSpeak => "Auto-speak replies",
            Tool::Krea => "Krea 2 prompts",
            Tool::TagImages => "Tag images",
            Tool::DetailedVision => "Detailed vision",
            Tool::WebResearch => "Web research",
        }
    }

    /// For the card's id.
    fn key(self) -> &'static str {
        match self {
            Tool::Roleplay => "roleplay",
            Tool::AutoSpeak => "speak",
            Tool::Krea => "krea",
            Tool::TagImages => "tag",
            Tool::DetailedVision => "vision",
            Tool::WebResearch => "web",
        }
    }
}

/// The colour of the line under a card's name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Ink {
    Muted,
    /// Held on by another tool.
    Accent,
    /// Can't work yet.
    Warn,
}

/// The pill beside the name in the panel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Badge {
    On,
    Off,
    /// Held on by another tool.
    AutoOn,
}

/// What a tool's card and the panel show.
pub(super) struct Shown {
    pub on: bool,
    /// The switch can be flipped: Krea 2 prompts holds Detailed vision on,
    /// and Tag images holds Web research off.
    pub usable: bool,
    /// The few words under the name.
    pub line: String,
    pub ink: Ink,
    /// The panel's text.
    pub about: String,
    /// What's missing before it can work, in red under the text.
    pub problem: Option<String>,
    pub badge: Badge,
}

impl Shown {
    fn plain(on: bool, line: &str, about: &str) -> Shown {
        Shown {
            on,
            usable: true,
            line: line.to_string(),
            ink: Ink::Muted,
            about: about.to_string(),
            problem: None,
            badge: if on { Badge::On } else { Badge::Off },
        }
    }
}

/// Which menu: AI Chat's, or the work assistant's in its card.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Menu {
    Chat,
    Assistant,
}

impl Menu {
    fn tools(self) -> &'static [Tool] {
        match self {
            Menu::Chat => &Tool::ALL,
            Menu::Assistant => &Tool::ASSISTANT,
        }
    }
}

fn shown(menu: Menu, tool: Tool, llm: &LlmState, settings: &Settings) -> Shown {
    match tool {
        Tool::Roleplay if menu == Menu::Assistant => Shown::plain(
            mode_on(llm, settings, ChatMode::Roleplay),
            "Answers as your character",
            "The assistant becomes your role play character — its name, persona, traits and diary — and can \
             still look at images, open views and generate. Set the character up with the gear above.",
        ),
        Tool::Roleplay => Shown::plain(
            mode_on(llm, settings, ChatMode::Roleplay),
            "Persona & memory",
            "The AI plays a character with its own name, persona and memories, kept apart from its main \
             memory. Set it up with the gear above.",
        ),
        Tool::AutoSpeak if menu == Menu::Assistant => Shown::plain(
            settings.ai_auto_speak,
            "Read replies aloud",
            "Read every reply aloud the moment it finishes — the send button stops it.",
        ),
        Tool::AutoSpeak => Shown::plain(
            settings.ai_auto_speak,
            "Read replies aloud",
            "Read every reply aloud the moment it finishes — click any reply's listen icon to stop.",
        ),
        Tool::Krea if has_the_krea_switch(llm) => for_the_character(llm, settings),
        Tool::Krea => Shown::plain(
            mode_on(llm, settings, ChatMode::Krea),
            "Prompt generator",
            "Turn a picture — or an idea in words — into a detailed prompt for Krea 2. Ask for changes \
             (\"make it night\") to rewrite it. Reads pictures with Detailed vision.",
        ),
        Tool::TagImages => Shown::plain(
            mode_on(llm, settings, ChatMode::TagImages),
            "Folder Tag Manager",
            "Tag the open folder with the AI: the image on the left, the Tag Manager on the right. The AI \
             sees each image's tags and can change them, with Undo.",
        ),
        Tool::DetailedVision => {
            // Held on while the Krea 2 writer is (it relies on it) — in the
            // chat: the assistant goes by the switch alone.
            let held = settings.ai_krea_prompts && menu == Menu::Chat;
            let about = if menu == Menu::Assistant {
                "Show the assistant an image whole plus a few close-up sections, so small details (eyes, hands, \
                 text, jewelry) aren't missed. It takes several times longer to read one."
            } else {
                "Show the AI the newest picture whole plus a few close-up sections, so small details (eyes, \
                 hands, text, jewelry) aren't missed. Replies start slower. Always on for the Krea 2 prompt generator."
            };
            let mut s = Shown::plain(settings.ai_detailed_vision || held, "Close-up crop analysis", about);
            if held {
                s.usable = false;
                s.line = "Auto-on with Krea 2".to_string();
                s.ink = Ink::Accent;
                s.badge = Badge::AutoOn;
            }
            s
        }
        Tool::WebResearch => super::web_research::tool_card(llm, settings),
    }
}

/// The Krea 2 card with role play's Advanced mode on: the switch gives Krea 2
/// to the character (src/roleplay/advanced.rs), which makes pictures with it
/// when asked. Off until the user flips it.
fn for_the_character(llm: &LlmState, settings: &Settings) -> Shown {
    let on = mode_on(llm, settings, ChatMode::Krea);
    let mut s = if on {
        Shown::plain(
            true,
            "Your character uses it",
            "Your character writes the prompts and makes the pictures itself, right in the chat: just ask for one. \
             Switch it off and it only talks.",
        )
    } else {
        Shown::plain(
            false,
            "Pictures by your character",
            "Switch this on to let your character make pictures: ask for one in the chat, and it writes the prompt \
             and Krea 2 makes it. To write prompts without a character, turn Role playing off.",
        )
    };
    // What Advanced mode rests for (`begin_generation`, src/llm.rs).
    let rests = if super::web_research::active(settings) {
        Some(("Paused by Web research", "while Web research is on. Turn that off"))
    } else if !llm.chats[llm.active_chat].docs().is_empty() {
        Some(("Paused by this chat's PDF", "in a chat with a PDF. Start a new chat"))
    } else {
        None
    };
    if let Some((line, when)) = rests.filter(|_| on) {
        s.line = line.to_string();
        s.about = format!("Your character makes pictures itself, but not {when} to ask for one.");
    } else if let Some(why) = &llm.advanced.no_pictures {
        s.problem = Some(why.clone());
        if on {
            s.ink = Ink::Warn;
            s.line = "Can't make pictures yet".to_string();
        }
    }
    s
}

/// Flip `tool`'s switch.
fn set(tool: Tool, llm: &mut LlmState, settings: &mut Settings, on: bool) {
    match tool {
        Tool::Roleplay => set_mode(llm, settings, ChatMode::Roleplay, on),
        Tool::Krea => set_mode(llm, settings, ChatMode::Krea, on),
        Tool::TagImages => set_mode(llm, settings, ChatMode::TagImages, on),
        Tool::AutoSpeak => {
            settings.ai_auto_speak = on;
            llm.auto_speak = on;
        }
        Tool::DetailedVision => {
            settings.ai_detailed_vision = on;
            llm.detailed_vision = on;
        }
        Tool::WebResearch => {
            settings.ai_web_research = on;
            llm.web_research = on;
        }
    }
}

/// The menu, while `llm.tools_open`: over the input card, its left edge on
/// the Tools button's (`button`). Clicking outside closes it, and so does its
/// gear (which opens AI Settings instead); flipping a switch doesn't.
pub(super) fn popup(button: &egui::Response, llm: &mut LlmState, settings: &mut Settings) {
    // Docked to the card's top edge like the model picker: the button sits
    // in the card's bottom row, so a gap from it alone would cover the draft.
    // (The card's rect is last frame's; before there is one, the button
    // stands in.)
    let dock = llm.input_rect.map_or(button.rect, |(card, _)| {
        egui::Rect::from_x_y_ranges(button.rect.x_range(), card.top()..=card.top())
    });
    // Opens upward (the card sits at the bottom).
    popup_at(Menu::Chat, button, dock, egui::RectAlign::TOP_START, llm, settings);
}

/// The work assistant's menu ([`Menu::Assistant`]), while `llm.tools_open`:
/// under its send box (`dock`: the box), its left edge on the Tools
/// button's. The assistant's card hangs from the top bar, so there's room
/// below it and none above.
pub(crate) fn assistant_popup(button: &egui::Response, dock: egui::Rect, llm: &mut LlmState, settings: &mut Settings) {
    let dock = egui::Rect::from_x_y_ranges(button.rect.x_range(), dock.bottom()..=dock.bottom());
    popup_at(Menu::Assistant, button, dock, egui::RectAlign::BOTTOM_START, llm, settings);
}

fn popup_at(
    menu: Menu,
    button: &egui::Response,
    dock: egui::Rect,
    align: egui::RectAlign,
    llm: &mut LlmState,
    settings: &mut Settings,
) {
    if !llm.tools_open {
        return;
    }
    let mut open = true;
    egui::Popup::from_response(button)
        .anchor(dock)
        .open_bool(&mut open)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .align(align)
        .width(INNER_W + 2.0 * MARGIN as f32 + 2.0)
        .gap(10.0)
        // The model picker's popover card: see-through glass in the Glass
        // themes.
        .frame(
            egui::Frame::new()
                .fill(super::picker_fill())
                .corner_radius(egui::CornerRadius::same(22))
                .inner_margin(egui::Margin::same(MARGIN))
                .stroke(egui::Stroke::new(1.0_f32, EDGE()))
                .shadow(egui::epaint::Shadow {
                    offset: [0, 16],
                    blur: 42,
                    spread: 0,
                    color: egui::Color32::from_black_alpha(165),
                }),
        )
        .show(|ui| contents(ui, menu, llm, settings));
    llm.tools_open &= open;
}

fn contents(ui: &mut egui::Ui, menu: Menu, llm: &mut LlmState, settings: &mut Settings) {
    // Both, or the width is only a minimum (see notes/ui-style-guide.md).
    ui.set_width(INNER_W);
    ui.set_max_width(INNER_W);

    // The header: its gear opens AI Settings — on the Role play tab while
    // role play is on.
    ui.horizontal(|ui| {
        ui.add_space(4.0);
        ui.label(egui::RichText::new("TOOLS").color(MUTED()).size(11.5).extra_letter_spacing(1.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let tip = if llm.roleplay.enabled { "Role play settings and memories" } else { "AI settings" };
            if icon_button(ui, egui::include_image!("../../icons/settings.svg"), 16.0, tip, true).clicked() {
                if llm.roleplay.enabled {
                    llm.ai_settings_tab = crate::ai_settings::AiTab::Roleplay;
                }
                llm.gen_settings_open = true;
                llm.tools_open = false;
            }
        });
    });
    ui.add_space(6.0);

    // A recessed well holding the cards and, under a hairline, the panel.
    egui::Frame::new()
        .fill(TEXT().gamma_multiply(0.035))
        .corner_radius(egui::CornerRadius::same(18))
        .inner_margin(egui::Margin::same(WELL_PAD))
        .stroke(egui::Stroke::new(1.0_f32, super::picker_hairline()))
        .show(ui, |ui| {
            let inspected = grid(ui, menu, llm, settings);
            ui.add_space(10.0);
            let (line, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover());
            ui.painter().rect_filled(line, 0.0, super::picker_hairline());
            ui.add_space(10.0);
            panel(ui, menu, llm, settings, inspected);
        });
}

/// The cards. Returns the tool the panel describes: the card under the
/// pointer, else the one it last was on (Role playing at first).
fn grid(ui: &mut egui::Ui, menu: Menu, llm: &mut LlmState, settings: &mut Settings) -> Tool {
    let tools = menu.tools();
    let w = ui.available_width();
    let card_w = (w - GAP) / 2.0;
    let rows = tools.len().div_ceil(2) as f32;
    let (_, area) = ui.allocate_space(egui::vec2(w, rows * CARD_H + (rows - 1.0) * GAP));
    let rect_of = |i: usize| {
        let (col, row) = ((i % 2) as f32, (i / 2) as f32);
        egui::Rect::from_min_size(
            area.min + egui::vec2(col * (card_w + GAP), row * (CARD_H + GAP)),
            egui::vec2(card_w, CARD_H),
        )
    };

    // The cards sense first, so their switches (added after) sit on top and
    // take the clicks. A card's own click only points the panel at it: a
    // stray click mustn't start a new chat (the modes do).
    let cards: Vec<egui::Response> = tools
        .iter()
        .enumerate()
        .map(|(i, t)| ui.interact(rect_of(i), egui::Id::new("ai_tools_card").with(t.key()), egui::Sense::click()))
        .collect();
    let keep_id = egui::Id::new("ai_tools_inspected");
    // (The one it last was on in the other menu may not be in this one.)
    let mut inspected = ui.data(|d| d.get_temp::<Tool>(keep_id)).filter(|t| tools.contains(t)).unwrap_or(Tool::Roleplay);
    let pointed = cards.iter().position(|c| c.contains_pointer());
    if let Some(i) = pointed {
        inspected = tools[i];
    }

    for (i, &tool) in tools.iter().enumerate() {
        let rect = rect_of(i);
        let s = shown(menu, tool, llm, settings);
        let id = cards[i].id;
        let t_on = ui.ctx().animate_bool_with_time(id.with("on"), s.on, 0.15);
        let t_in = ui.ctx().animate_bool_with_time(id.with("in"), tool == inspected, 0.12);

        // Off: a faint card; on: tinted blue like the model picker's chosen
        // model. The one the panel describes is lifted, with a blue rim.
        let fill = TEXT()
            .gamma_multiply(0.045)
            .lerp_to_gamma(TEXT().gamma_multiply(0.10), t_in)
            .lerp_to_gamma(super::THINK_BLUE.gamma_multiply(0.15 + 0.06 * t_in), t_on);
        let rim = TEXT()
            .gamma_multiply(0.09)
            .lerp_to_gamma(super::picker_badge_ink().gamma_multiply(0.42), t_in)
            .lerp_to_gamma(super::picker_blue().gamma_multiply(0.38 + 0.4 * t_in), t_on);
        let radius = egui::CornerRadius::same(12);
        let p = ui.painter();
        p.rect_filled(rect, radius, fill);
        p.rect_stroke(rect, radius, egui::Stroke::new(1.0_f32, rim), egui::StrokeKind::Inside);

        // The switch, top right.
        let sw = egui::Rect::from_min_size(
            egui::pos2(rect.right() - CARD_PAD_X - SWITCH.x, rect.top() + CARD_PAD_Y),
            SWITCH,
        );
        // In a child that doesn't move the grid's cursor (a scope would
        // put it back up to the switch, under the grid's last row).
        let mut on = s.on;
        let mut child = ui.new_child(egui::UiBuilder::new().id_salt(("ai_tools_switch", tool.key())).max_rect(sw));
        if !s.usable {
            child.disable();
        }
        let resp = crate::settings::switch(&mut child, &mut on);
        resp.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::Checkbox, s.usable, on, tool.name()));
        if resp.changed() {
            set(tool, llm, settings, on);
            inspected = tool;
        } else if resp.has_focus() && pointed.is_none() {
            inspected = tool; // reached with the keyboard
        }

        // The name beside it, the line under both.
        let x = rect.left() + CARD_PAD_X;
        let name_w = sw.left() - 8.0 - x;
        let name = one_line(ui, tool.name(), egui::FontId::proportional(13.5), TEXT(), name_w);
        ui.painter().galley(egui::pos2(x, sw.center().y - name.size().y / 2.0), name, TEXT());
        let ink = match s.ink {
            Ink::Muted => MUTED(),
            Ink::Accent => super::picker_badge_ink(),
            Ink::Warn => warn_ink(),
        };
        let line = one_line(ui, &s.line, egui::FontId::proportional(11.5), ink, rect.width() - 2.0 * CARD_PAD_X);
        ui.painter().galley(egui::pos2(x, rect.bottom() - CARD_PAD_Y - line.size().y), line, ink);
    }

    ui.data_mut(|d| d.insert_temp(keep_id, inspected));
    inspected
}

/// The panel under the cards: the inspected tool's name, whether it's on,
/// and what it does.
fn panel(ui: &mut egui::Ui, menu: Menu, llm: &LlmState, settings: &Settings, tool: Tool) {
    let s = shown(menu, tool, llm, settings);
    let dark = !is_light();
    egui::Frame::new()
        .fill(if dark { egui::Color32::from_black_alpha(64) } else { egui::Color32::from_black_alpha(10) })
        .corner_radius(egui::CornerRadius::same(12))
        .inner_margin(egui::Margin::symmetric(12, 10))
        .stroke(egui::Stroke::new(1.0_f32, super::picker_hairline()))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let w = ui.available_width();
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(tool.name()).color(TEXT()).font(crate::settings::bold(13.5)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| badge(ui, s.badge));
            });
            ui.add_space(3.0);

            // As tall as the longest text, so the menu — which grows upward
            // from the input card — never moves under the pointer as it goes
            // from card to card.
            let gap = ui.spacing().item_spacing.y;
            let tallest = menu
                .tools()
                .iter()
                .map(|&t| {
                    let s = shown(menu, t, llm, settings);
                    let mut h = ui.fonts_mut(|f| f.layout(s.about, about_font(), TEXT(), w)).size().y;
                    if let Some(p) = s.problem {
                        h += gap + ui.fonts_mut(|f| f.layout(p, problem_font(), TEXT(), w)).size().y;
                    }
                    h
                })
                .fold(0.0_f32, f32::max);
            ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                ui.set_min_height(tallest);
                ui.label(egui::RichText::new(&s.about).font(about_font()).color(TEXT().gamma_multiply(0.8)));
                if let Some(p) = &s.problem {
                    ui.label(egui::RichText::new(p).font(problem_font()).color(warn_ink()));
                }
            });
        });
}

fn about_font() -> egui::FontId {
    egui::FontId::proportional(12.0)
}

fn problem_font() -> egui::FontId {
    egui::FontId::proportional(11.5)
}

/// Red that reads on the menu (lighter on the dark themes).
fn warn_ink() -> egui::Color32 {
    if is_light() { egui::Color32::from_rgb(200, 50, 50) } else { egui::Color32::from_rgb(235, 110, 110) }
}

/// `text` on one line, cut short with "…" past `max_w`.
fn one_line(ui: &egui::Ui, text: &str, font: egui::FontId, ink: egui::Color32, max_w: f32) -> Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::simple_singleline(text.to_string(), font, ink);
    job.wrap = egui::text::TextWrapping::truncate_at_width(max_w);
    ui.fonts_mut(|f| f.layout_job(job))
}

/// The ON / OFF / AUTO-ON pill.
fn badge(ui: &mut egui::Ui, b: Badge) {
    const GREEN: egui::Color32 = egui::Color32::from_rgb(46, 160, 67);
    let (text, fill, rim, ink) = match b {
        Badge::On => ("ON", GREEN.gamma_multiply(0.2), GREEN.gamma_multiply(0.4), super::picker_ink(GREEN, 0.55)),
        Badge::Off => ("OFF", TEXT().gamma_multiply(0.08), TEXT().gamma_multiply(0.1), MUTED()),
        Badge::AutoOn => (
            "AUTO-ON",
            super::THINK_BLUE.gamma_multiply(0.2),
            super::picker_blue().gamma_multiply(0.4),
            super::picker_badge_ink(),
        ),
    };
    let mut job = egui::text::LayoutJob::default();
    job.append(
        text,
        0.0,
        egui::TextFormat {
            font_id: crate::settings::bold(9.5),
            color: ink,
            extra_letter_spacing: 0.8,
            ..Default::default()
        },
    );
    let galley = ui.fonts_mut(|f| f.layout_job(job));
    let (rect, _) = ui.allocate_exact_size(galley.size() + egui::vec2(16.0, 6.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, egui::CornerRadius::same(9), fill);
    p.rect_stroke(rect, egui::CornerRadius::same(9), egui::Stroke::new(1.0_f32, rim), egui::StrokeKind::Inside);
    p.galley(rect.center() - galley.size() / 2.0, galley, ink);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roleplay::app_settings::PictureSettings;
    use crate::slider::rig::Rig;

    struct Scene {
        llm: LlmState,
        settings: Settings,
        fonts: bool,
    }

    fn scene(ui: &mut egui::Ui, s: &mut Scene) {
        if !s.fonts {
            // The app's bold face (main.rs loads it), here a stand-in; the
            // new fonts are there from the next frame.
            let mut fonts = egui::FontDefinitions::default();
            let plain = fonts.families[&egui::FontFamily::Proportional].clone();
            fonts.families.insert(crate::settings::bold(12.0).family, plain);
            ui.ctx().set_fonts(fonts);
            s.fonts = true;
            return;
        }
        contents(ui, Menu::Chat, &mut s.llm, &mut s.settings);
    }

    /// The menu with role play on, and its Advanced mode as given.
    fn menu(advanced: bool) -> Rig<Scene> {
        let mut llm = LlmState::default();
        llm.roleplay = crate::roleplay::RoleplayState { enabled: true, advanced, ..Default::default() };
        llm.advanced.picture_settings = Some(PictureSettings { size: 1024, steps: 8 });
        let mut rig = Rig::new(Scene { llm, settings: Settings::default(), fonts: false }, scene);
        rig.screen = egui::vec2(800.0, 800.0);
        rig.idle();
        rig
    }

    fn krea(rig: &Rig<Scene>) -> Shown {
        shown(Menu::Chat, Tool::Krea, &rig.state.llm, &rig.state.settings)
    }

    /// A click on the Krea 2 card's switch.
    fn flip_krea(rig: &mut Rig<Scene>) {
        let name = rig.texts("Krea 2 prompts").into_iter().min_by(|a, b| a.top().total_cmp(&b.top())).unwrap();
        rig.click(egui::pos2(name.left() + 142.0, name.center().y));
        rig.idle();
    }

    /// The Role playing card's switch.
    fn flip_role_play(rig: &mut Rig<Scene>) {
        let name = rig.texts("Role playing").into_iter().min_by(|a, b| a.top().total_cmp(&b.top())).unwrap();
        rig.click(egui::pos2(name.left() + 142.0, name.center().y));
        rig.idle();
    }

    /// Whether each is on: role play, and Krea 2 as the menu shows it.
    fn both(rig: &Rig<Scene>) -> (bool, bool) {
        (rig.state.llm.roleplay.enabled, krea(rig).on)
    }

    /// Advanced mode: the two go together, and only the user turns Krea 2
    /// on — flipping Role playing leaves it the way it was.
    #[test]
    fn krea_2_is_its_own_switch_in_advanced_mode() {
        let mut rig = menu(true);
        rig.state.llm.roleplay.enabled = false;
        rig.idle();
        assert_eq!(both(&rig), (false, false));
        flip_role_play(&mut rig);
        assert_eq!(both(&rig), (true, false), "not with role play");
        assert!(krea(&rig).usable && !rig.state.llm.roleplay.pictures);

        // On, in the same chat, and still role play.
        let chat = rig.state.llm.chats[rig.state.llm.active_chat].id;
        flip_krea(&mut rig);
        assert_eq!(both(&rig), (true, true));
        assert!(rig.state.llm.roleplay.pictures && !rig.state.settings.ai_krea_prompts, "the character's, not the prompt writer's");
        assert_eq!(rig.state.llm.chats[rig.state.llm.active_chat].id, chat);
        assert!(crate::roleplay::RoleplayState::load().pictures, "kept for the next start");
        flip_krea(&mut rig);
        assert_eq!(both(&rig), (true, false));

        // Left on, it's on with role play off (the prompt writer) and on.
        flip_krea(&mut rig);
        flip_role_play(&mut rig);
        assert_eq!(both(&rig), (false, true));
        assert!(rig.state.settings.ai_krea_prompts && !rig.state.llm.roleplay.pictures);
        flip_role_play(&mut rig);
        assert_eq!(both(&rig), (true, true));
        assert!(!rig.state.settings.ai_krea_prompts && rig.state.llm.roleplay.pictures);

        // Tag images takes the place of both.
        set(Tool::TagImages, &mut rig.state.llm, &mut rig.state.settings, true);
        assert_eq!(both(&rig), (false, false));
        flip_role_play(&mut rig);
        assert_eq!(both(&rig), (true, false));
        let _ = std::fs::remove_file(crate::roleplay::test_store_path());
    }

    /// The card says why there are no pictures, and keeps its switch.
    #[test]
    fn krea_2_says_why_the_character_cant() {
        let mut rig = menu(true);
        // Not set up yet: said before it's switched on, too.
        rig.state.llm.advanced.no_pictures = Some("Krea 2 isn't downloaded yet.".into());
        let s = krea(&rig);
        assert!(!s.on && s.usable && s.ink == Ink::Muted);
        assert_eq!(s.problem.as_deref(), Some("Krea 2 isn't downloaded yet."));
        rig.state.llm.roleplay.pictures = true;
        let s = krea(&rig);
        assert!(s.on && s.usable && s.ink == Ink::Warn && s.problem.is_some());
        // Web research: Advanced mode rests.
        rig.state.settings.ai_web_research = true;
        let s = krea(&rig);
        assert!(s.on && s.usable && s.line == "Paused by Web research");
        rig.state.settings.ai_web_research = false;

        // A build that makes no pictures, and role play off: the prompt
        // writer's own card.
        let had = rig.state.llm.advanced.picture_settings.take();
        assert!(!krea(&rig).on && krea(&rig).line == "Prompt generator");
        rig.state.llm.advanced.picture_settings = had;
        rig.state.llm.roleplay.enabled = false;
        assert!(!krea(&rig).on && krea(&rig).line == "Prompt generator");
    }

    /// Without it, the two are still one at a time.
    #[test]
    fn krea_2_takes_plain_role_plays_place() {
        let mut rig = menu(false);
        assert!(krea(&rig).usable && !krea(&rig).on);
        flip_krea(&mut rig);
        assert_eq!(both(&rig), (false, true));
        flip_role_play(&mut rig);
        assert_eq!(both(&rig), (true, false));
        let _ = std::fs::remove_file(crate::roleplay::test_store_path());
    }
}
