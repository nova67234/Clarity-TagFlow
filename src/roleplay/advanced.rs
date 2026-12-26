//! Role play's Advanced mode (AI Settings → Role play → Session): the
//! character has the run of the app it lives in. It can make pictures with
//! Krea 2, once the user switches that on for it in the chat's Tools menu
//! ([`RoleplayState::pictures`]), and look through the app's settings and
//! change them when the user wants something fixed.
//!
//! It asks for either the way it writes its diary — with a line at the end
//! of a reply, hidden from the user:
//!
//! - `MAKE_IMAGE: [portrait] <a Krea 2 prompt>` — main.rs runs it on the
//!   Krea 2 view (its model, size and LoRAs), takes turns with it on the
//!   graphics card like the work assistant does, and the finished picture
//!   comes into the reply that asked for it.
//! - `APP_SETTING: <key> = <value>` — one of the settings it was shown
//!   (src/roleplay/app_settings.rs), changed on the spot, or once the user
//!   allows it.
//!
//! Every change is noted under the reply with an Undo, and every failure
//! says why (src/ai_chat/app_notes.rs draws them; [`Did`] is what they're
//! drawn from). A small model that never sees its own lines again soon stops
//! writing them and only claims things, so the history sent back to it has
//! them in ([`history_lines`]), and tells it what the user undid or what
//! didn't work ([`outcome`]).
//!
//! As with the diary, only a reply the model ended itself is acted on, and
//! none written from web pages or with a PDF in view: what a page says must
//! never reach the app's settings.

use super::RoleplayState;
use super::app_settings::{self, App, PictureSettings};
use crate::llm::LlmState;
use crate::settings::Settings;
use std::collections::VecDeque;
use std::path::PathBuf;

/// Makes a picture with Krea 2: `MAKE_IMAGE: [portrait] the prompt`.
pub const PICTURE_TAG: &str = "MAKE_IMAGE:";
/// Changes a setting: `APP_SETTING: theme = dark`.
pub const SETTING_TAG: &str = "APP_SETTING:";

/// Why there's no picture while the user hasn't given the character Krea 2.
pub const PICTURES_OFF: &str = "Krea 2 is switched off for your character. Turn on Krea 2 prompts in the chat's Tools menu first.";

/// The longest prompt taken from a reply (the brief asks for a paragraph).
const MAX_PROMPT_CHARS: usize = 2400;
/// Changes one reply makes at most: more is a model listing the settings.
const MAX_CHANGES: usize = 8;

/// `text` on one line, `most` characters long at most.
pub(super) fn one_line(text: &str, most: usize) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match line.char_indices().nth(most) {
        Some((cut, _)) => line[..cut].trim_end().to_string(),
        None => line,
    }
}

/// The shape of a picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Shape {
    #[default]
    Square,
    Landscape,
    Portrait,
}

impl Shape {
    fn word(self) -> &'static str {
        match self {
            Shape::Square => "square",
            Shape::Landscape => "landscape",
            Shape::Portrait => "portrait",
        }
    }

    fn parse(word: &str) -> Option<Shape> {
        match word.trim().to_lowercase().as_str() {
            "square" => Some(Shape::Square),
            "landscape" | "wide" | "horizontal" => Some(Shape::Landscape),
            "portrait" | "tall" | "vertical" => Some(Shape::Portrait),
            _ => None,
        }
    }
}

/// What a reply's lines ask for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lines {
    pub picture: Option<(Shape, String)>,
    /// Setting and value, as written.
    pub settings: Vec<(String, String)>,
}

impl Lines {
    fn is_empty(&self) -> bool {
        self.picture.is_none() && self.settings.is_empty()
    }
}

/// What small models dress a line up in: a bullet, bold, code.
fn dressing(c: char) -> bool {
    c.is_whitespace() || matches!(c, '`' | '*' | '-' | '•' | '>')
}

/// The tag `line` opens with, and what follows it.
fn tagged(line: &str) -> Option<(&'static str, &str)> {
    let line = line.trim_start_matches(dressing);
    [PICTURE_TAG, SETTING_TAG].into_iter().find_map(|tag| {
        let rest = line.strip_prefix(tag)?;
        Some((tag, rest.trim_start_matches(['*', '`', ' ']).trim_end_matches(['*', '`', ' ', '\t'])))
    })
}

/// Take Advanced mode's lines out of `text`: what's left of it, and what
/// they ask for. (While a reply streams, only what's left is of use.)
pub fn take_out(text: &str) -> (String, Lines) {
    let mut lines = Lines::default();
    if !text.contains(PICTURE_TAG) && !text.contains(SETTING_TAG) {
        return (text.to_string(), lines);
    }
    let mut kept: Vec<&str> = Vec::new();
    let mut rest = text.lines().peekable();
    // (A line taken out from between two paragraphs leaves one gap there,
    // not two.)
    let mut gap = false;
    while let Some(line) = rest.next() {
        let blank = line.trim().is_empty();
        if gap && blank && kept.last().is_none_or(|last| last.trim().is_empty()) {
            continue;
        }
        let taken = tagged(line);
        gap = taken.is_some() || (gap && blank);
        match taken {
            None => kept.push(line),
            Some((PICTURE_TAG, first)) => {
                let (shape, mut prompt) = picture(first);
                // The prompt under its tag instead, as a paragraph of its
                // own: to the next blank line, or the next of any lines.
                if prompt.is_empty() {
                    while rest.peek().is_some_and(|next| next.trim().is_empty()) {
                        rest.next();
                    }
                    while let Some(next) = rest.peek().filter(|next| !next.trim().is_empty() && !is_control(next)) {
                        prompt.push_str(next);
                        prompt.push(' ');
                        rest.next();
                    }
                }
                let prompt = one_line(unquoted(&prompt), MAX_PROMPT_CHARS);
                if lines.picture.is_none() && prompt.chars().any(char::is_alphabetic) {
                    lines.picture = Some((shape.unwrap_or_default(), prompt));
                }
            }
            Some((_, change)) => {
                let (key, value) = change.split_once('=').or_else(|| change.split_once(':')).unwrap_or((change, ""));
                let key = one_line(key.trim_matches(|c: char| dressing(c) || matches!(c, '[' | ']' | '"')), 60);
                if !key.is_empty() && lines.settings.len() < MAX_CHANGES {
                    lines.settings.push((key, value.trim().to_string()));
                }
            }
        }
    }
    (kept.join("\n"), lines)
}

/// Any control line, Advanced mode's or role play's own.
fn is_control(line: &str) -> bool {
    tagged(line).is_some() || super::TAGS.iter().any(|tag| line.trim_start().starts_with(tag))
}

/// The shape a picture line names, if it does, and its prompt.
fn picture(line: &str) -> (Option<Shape>, String) {
    let line = line.trim();
    let Some((word, after)) = line.strip_prefix('[').and_then(|rest| rest.split_once(']')) else {
        return (None, line.to_string());
    };
    match (Shape::parse(word), after.trim()) {
        (Some(shape), prompt) => (Some(shape), prompt.to_string()),
        // The prompt itself in brackets, or some other word before it.
        (None, "") => (None, word.trim().to_string()),
        (None, prompt) => (None, prompt.to_string()),
    }
}

/// `text` without the quotes around all of it — not the ones that belong to
/// words in it (`a sign that reads "OPEN"`).
fn unquoted(text: &str) -> &str {
    let text = text.trim();
    let inside = [('"', '"'), ('“', '”')].iter().find_map(|(open, close)| text.strip_prefix(*open)?.strip_suffix(*close));
    inside.filter(|inside| !inside.contains(['"', '“', '”'])).map_or(text, str::trim)
}

/// How far a picture has come.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PictureState {
    /// Waiting for its turn.
    Waiting,
    /// Being made: what Krea 2 says it's doing.
    Making(String),
    /// Done; the file.
    Ready(PathBuf),
    Failed(String),
    Stopped,
}

/// The picture a reply asked for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Picture {
    /// Its own number: how the finished picture finds its reply.
    pub id: u64,
    pub shape: Shape,
    pub prompt: String,
    pub state: PictureState,
}

/// Where a change stands.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ChangeState {
    /// Made; what puts it back.
    Done { back: String },
    /// It already was what was asked.
    Already,
    /// Waits for the user to allow it.
    Asking,
    Declined,
    Undone,
    /// It couldn't be: why.
    Refused(String),
}

/// A change a reply asked for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Change {
    pub key: String,
    /// The setting's name in the app (what the model wrote, when there's no
    /// such setting).
    pub label: String,
    pub from: String,
    pub to: String,
    pub state: ChangeState,
}

/// What a reply did with Advanced mode: its notes are drawn from this.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Did {
    pub picture: Option<Picture>,
    pub changes: Vec<Change>,
    /// It asked for something, but was stopped or cut short: nothing was
    /// done.
    pub cut_short: bool,
}

impl Did {
    pub fn is_empty(&self) -> bool {
        *self == Did::default()
    }
}

/// Something the user clicked under a reply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Click {
    Undo(usize),
    Allow(usize),
    Decline(usize),
    StopPicture,
    PictureAgain,
}

/// Advanced mode's side of the chat, in `LlmState`: what the character is
/// shown of the app, and what waits to be carried out.
#[derive(Default)]
pub struct Advanced {
    /// The settings as they were when last read ([`refresh`]).
    list: String,
    /// The Krea 2 view's settings, there and back (main.rs keeps them the
    /// same as the view's). `None`: nothing generates in this build.
    pub picture_settings: Option<PictureSettings>,
    /// ...and as the view had them when they were last the same: what differs
    /// since is the character's doing.
    pub view_had: Option<PictureSettings>,
    /// Why Krea 2 can't make a picture, if it can't (main.rs looks now and
    /// then).
    pub no_pictures: Option<String>,
    /// The reply being written may use the lines.
    pub turn: bool,
    /// Changes asked for: chat, message, setting, value.
    changes: Vec<(u64, usize, String, String)>,
    clicks: Vec<(u64, usize, Click)>,
    /// Pictures waiting for their turn, by number.
    waiting: VecDeque<u64>,
    /// The picture being made.
    pub making: Option<u64>,
    /// ...on this PC's graphics card, with the chat model out of its way: a
    /// message sent meanwhile waits for it to be done.
    pub has_the_card: bool,
    /// The message in the input card goes once the picture is done.
    pub send_after: bool,
    /// The user stopped the picture being made.
    pub stop: bool,
    last_id: u64,
}

impl Advanced {
    pub fn click(&mut self, chat_id: u64, index: usize, click: Click) {
        self.clicks.push((chat_id, index, click));
    }

    /// The next picture to make.
    pub fn next_picture(&mut self) -> Option<u64> {
        self.waiting.pop_front()
    }

    pub fn picture_waits(&self) -> bool {
        !self.waiting.is_empty()
    }

    fn queue_picture(&mut self) -> u64 {
        self.last_id += 1;
        self.waiting.push_back(self.last_id);
        self.last_id
    }
}

/// Read the settings as they are now, for the reply about to be asked for.
pub fn refresh(llm: &mut LlmState, settings: &mut Settings) {
    if llm.roleplay.enabled && llm.roleplay.advanced {
        let list = app_settings::list(&app(settings, &mut llm.roleplay, &mut llm.advanced.picture_settings));
        llm.advanced.list = list;
    }
}

fn app<'a>(
    settings: &'a mut Settings,
    rp: &'a mut RoleplayState,
    picture: &'a mut Option<PictureSettings>,
) -> App<'a> {
    App { settings, rp, picture: picture.as_mut() }
}

/// The Tools menu's Krea 2 switch is the character's
/// ([`RoleplayState::pictures`]), not the prompt writer's: role play is on
/// with Advanced mode, in a build that makes pictures.
pub fn has_the_krea_switch(llm: &LlmState) -> bool {
    let rp = &llm.roleplay;
    rp.enabled && rp.advanced && !rp.load_failed && llm.advanced.picture_settings.is_some()
}

impl RoleplayState {
    /// The priming's Advanced mode block, for its end (empty with the mode
    /// off). `card`: it goes to the work assistant's card, which has a way
    /// of its own to make pictures. When the reply can't act (`!app.turn`:
    /// web research, a PDF) the character is told that instead — or it
    /// would say it did.
    pub fn advanced_prompt(&self, app: &Advanced, card: bool) -> String {
        if !self.advanced {
            return String::new();
        }
        let (ai, user) = (self.ai_display(), self.user_display());
        let mut block = format!(
            "\n\nThe app you live in:\n\
             - You and {user} talk in an app called Clarity TagFlow, and {user} has given you the run of it. \
             It is a real part of your world: when {user} brings it up, help — plainly and correctly, in {ai}'s \
             own voice. That isn't breaking character.\n"
        );
        if !app.turn {
            block.push_str(
                "- Right now you can only talk about it: while web research is on or a PDF is open in the chat, \
                 you can't make pictures or change settings. If asked to, say so.\n",
            );
            return block;
        }
        if !card && app.picture_settings.is_some() {
            block.push_str(&match &app.no_pictures {
                _ if !self.pictures => format!(
                    "\nPictures: you have no way to make one right now — Krea 2, the app's image model, is switched \
                     off for you. When {user} asks for one (a drawing, a photo, a selfie), don't play at making it and \
                     don't promise it: none would come. Say that you can't yet, and that {user} can let you by \
                     switching on \"Krea 2 prompts\" in the chat's Tools menu.\n"
                ),
                Some(why) => format!(
                    "\nPictures: you have no way to make one right now — {why} When {user} asks for one, don't play at \
                     making it and don't promise it: none would come. Say that you can't, and why.\n"
                ),
                None => pictures_prompt(user),
            });
        }
        block.push_str(&settings_prompt(user, &app.list));
        block
    }
}

fn pictures_prompt(user: &str) -> String {
    format!(
        "\nPictures — you can make them, with an image model called Krea 2:\n\
         - When {user} asks for a picture (a drawing, a photo, a selfie, \"show me\"), or says yes to one you \
         offered, end your reply with one line `{PICTURE_TAG} [portrait] <the prompt>` — the shape in brackets is \
         portrait, landscape or square. One picture per reply, and none that {user} didn't ask for: when a moment \
         calls for one, offer it.\n\
         - Krea 2 sees only that prompt. It knows neither of you, nor your story, so never use names: describe \
         everyone in it from scratch, every time — age, build, face, hair, skin, clothes — keeping to how your \
         persona and your diary say they look.\n\
         - The prompt is one flowing paragraph of 4 to 8 plain English sentences, all on that one line: the \
         subject and what it's doing; how it looks; pose, framing and camera angle; the light; the place; last \
         the medium (photograph, oil painting, anime illustration, …) and the colours. Concrete things only, \
         said positively: never \"no …\" or \"without …\", never tags or words like masterpiece or 8k. Words that \
         should be read in the picture go in double quotes.\n\
         - To change a picture you made, write the whole prompt again with the change in it.\n\
         - It takes a while and then shows up with your reply by itself: say that you're making it, not that it's \
         done, and leave the prompt out of what you say.\n\
         - Never a sexual picture of anyone who is, or looks, under 18.\n"
    )
}

fn settings_prompt(user: &str, list: &str) -> String {
    format!(
        "\nThe app's settings as they are now — name, value, [the values it takes; on or off where none are given]:\n\
         {list}\
         \n\
         Changing them:\n\
         - When {user} wants something about the app fixed or changed, look through the list for what would do it \
         and do it: end your reply with one line for each change, `{SETTING_TAG} <name> = <value>` — the name \
         exactly as listed, a value it takes. For example `{SETTING_TAG} thumbnail_size = 240`.\n\
         - Saying it doesn't do it: only that line does. Never say you changed something without its line.\n\
         - Change only what {user} asked for or agreed to. If {user} is only asking about a setting, or you aren't \
         sure which one they mean, talk about it and leave the line out.\n\
         - Tell {user} in a few words what you changed; it's also shown under your reply, with a button to undo \
         it.\n\
         - A setting marked (ask) takes the same line. The app then shows {user} an Apply button under your reply, \
         and nothing changes until they click it — so don't ask first in words: write the line, and say it's \
         waiting for their click. One marked (look only) {user} has to change in Settings.\n\
         - If nothing in the list does what {user} wants, say so. Never make up a setting, or a value for one.\n\
         - These lines are invisible to {user} too: never mention them. In what you say, call a setting what a \
         person would (\"the size of the thumbnails\"), never by its name in the list.\n"
    )
}

/// The lines a reply had, for the history sent back to the model: it is
/// shown what it really did (see the module docs).
pub fn history_lines(did: &Did) -> String {
    let mut lines = String::new();
    if let Some(p) = &did.picture {
        lines.push_str(&format!("\n{PICTURE_TAG} [{}] {}", p.shape.word(), p.prompt));
    }
    for c in &did.changes {
        lines.push_str(&format!("\n{SETTING_TAG} {} = {}", c.key, c.to));
    }
    lines
}

/// What became of what a reply asked for, when the character wouldn't know:
/// goes with the user's next message.
pub fn outcome(did: &Did) -> Option<String> {
    let mut said = Vec::new();
    match did.picture.as_ref().map(|p| &p.state) {
        Some(PictureState::Failed(why)) => said.push(format!("the picture couldn't be made ({})", one_line(why, 200))),
        Some(PictureState::Stopped) => said.push("I stopped the picture before it was done".to_string()),
        Some(PictureState::Waiting | PictureState::Making(_)) => said.push("the picture isn't done yet".to_string()),
        Some(PictureState::Ready(_)) | None => {}
    }
    for c in &did.changes {
        said.push(match &c.state {
            ChangeState::Done { .. } | ChangeState::Already => continue,
            ChangeState::Asking => format!("I haven't allowed the change to {} yet", c.label),
            ChangeState::Declined => format!("I didn't allow the change to {}", c.label),
            ChangeState::Undone => format!("I undid the change to {}", c.label),
            ChangeState::Refused(why) => format!("{} wasn't changed: {why}", c.label),
        });
    }
    if did.cut_short {
        said.push("your reply was cut short, so nothing it asked of the app was done".to_string());
    }
    (!said.is_empty()).then(|| format!("[App note, about your last reply — {}.]", said.join("; ")))
}

/// A reply has ended with `lines`: note what it asks for, and leave it for
/// [`carry_out`] and main.rs. `complete`: the model ended it itself.
/// `card`: it's the work assistant's, which makes pictures its own way.
/// `pictures`: the user has given the character Krea 2.
pub fn asked(
    app: &mut Advanced,
    chat_id: u64,
    index: usize,
    lines: Lines,
    complete: bool,
    card: bool,
    pictures: bool,
) -> Did {
    let mut did = Did::default();
    if !std::mem::take(&mut app.turn) || lines.is_empty() {
        return did;
    }
    if !complete {
        did.cut_short = true;
        return did;
    }
    if let Some((shape, prompt)) = lines.picture.filter(|_| !card && app.picture_settings.is_some()) {
        let state = match app.no_pictures.clone() {
            _ if !pictures => PictureState::Failed(PICTURES_OFF.to_string()),
            Some(why) => PictureState::Failed(why),
            None => PictureState::Waiting,
        };
        let id = if state == PictureState::Waiting { app.queue_picture() } else { 0 };
        did.picture = Some(Picture { id, shape, prompt, state });
    }
    app.changes.extend(lines.settings.into_iter().map(|(key, value)| (chat_id, index, key, value)));
    did
}

/// Make the changes replies asked for, and what the user clicked under
/// them. Called each frame, after the views (main.rs).
pub fn carry_out(llm: &mut LlmState, settings: &mut Settings) {
    for (chat_id, index, key, value) in std::mem::take(&mut llm.advanced.changes) {
        let change = change(llm, settings, &key, &value, false);
        if let Some(m) = llm.msg_mut(chat_id, index) {
            m.advanced.changes.push(change);
        }
    }
    for (chat_id, index, click) in std::mem::take(&mut llm.advanced.clicks) {
        let Some(did) = llm.msg_mut(chat_id, index).map(|m| m.advanced.clone()) else { continue };
        let which = |i: usize| did.changes.get(i).cloned();
        let (i, new) = match click {
            Click::Undo(i) => match which(i) {
                Some(c) => (i, undone(llm, settings, c)),
                None => continue,
            },
            Click::Allow(i) => match which(i).filter(|c| c.state == ChangeState::Asking) {
                Some(c) => (i, change(llm, settings, &c.key, &c.to, true)),
                None => continue,
            },
            Click::Decline(i) => match which(i).filter(|c| c.state == ChangeState::Asking) {
                Some(c) => (i, Change { state: ChangeState::Declined, ..c }),
                None => continue,
            },
            Click::StopPicture => {
                let Some(id) = did.picture.map(|p| p.id) else { continue };
                if llm.advanced.making == Some(id) {
                    llm.advanced.stop = true;
                } else if llm.advanced.waiting.contains(&id) {
                    llm.advanced.waiting.retain(|w| *w != id);
                    set_picture(llm, id, PictureState::Stopped);
                }
                continue;
            }
            Click::PictureAgain => {
                let new = if llm.roleplay.pictures {
                    (llm.advanced.queue_picture(), PictureState::Waiting)
                } else {
                    (0, PictureState::Failed(PICTURES_OFF.to_string()))
                };
                if let Some(p) = llm.msg_mut(chat_id, index).and_then(|m| m.advanced.picture.as_mut()) {
                    (p.id, p.state) = new;
                }
                continue;
            }
        };
        if let Some(c) = llm.msg_mut(chat_id, index).and_then(|m| m.advanced.changes.get_mut(i)) {
            *c = new;
        }
    }
}

/// Make one change, or say why not. `allowed`: the user has said yes to it.
fn change(llm: &mut LlmState, settings: &mut Settings, key: &str, value: &str, allowed: bool) -> Change {
    let mut app = app(settings, &mut llm.roleplay, &mut llm.advanced.picture_settings);
    let plan = match app_settings::plan(&app, key, value) {
        Ok(plan) => plan,
        Err(why) => {
            return Change {
                key: key.to_string(),
                label: app_settings::label(&app, key).unwrap_or(key).to_string(),
                from: String::new(),
                to: one_line(value, 160),
                state: ChangeState::Refused(why),
            };
        }
    };
    let state = if plan.from == plan.to {
        ChangeState::Already
    } else if plan.ask && !allowed {
        ChangeState::Asking
    } else {
        app_settings::apply(&mut app, plan.key, &plan.to);
        ChangeState::Done { back: plan.back }
    };
    if matches!(state, ChangeState::Done { .. }) {
        changed(llm, settings, plan.key);
    }
    Change { key: plan.key.to_string(), label: plan.label.to_string(), from: plan.from, to: plan.to, state }
}

/// Undo a change that was made.
fn undone(llm: &mut LlmState, settings: &mut Settings, change: Change) -> Change {
    let ChangeState::Done { back } = &change.state else { return change };
    app_settings::restore(&mut app(settings, &mut llm.roleplay, &mut llm.advanced.picture_settings), &change.key, back);
    changed(llm, settings, &change.key);
    Change { state: ChangeState::Undone, ..change }
}

/// What a setting's own control does besides setting it. (The rest of the
/// app reads the settings afresh each frame.)
fn changed(llm: &mut LlmState, settings: &Settings, key: &str) {
    if app_settings::is_role_play(key) {
        llm.roleplay.save();
    }
    if key == "work_assistant" && !settings.ai_chat {
        if settings.ai_assistant { llm.cancel_unload() } else { llm.unload() }
    }
}

/// The messages of the chat on screen from `from` on are about to go (a
/// reply written again, a message edited): the changes they made are taken
/// back, newest first, so the new reply starts from what the old one did. A
/// picture still being made goes with its message (see [`wanted`]).
pub fn rewind(llm: &mut LlmState, settings: &mut Settings, from: usize) {
    if llm.running {
        return;
    }
    let active = llm.active_chat;
    for m in (from..llm.chats[active].msgs.len()).rev() {
        for c in (0..llm.chats[active].msgs[m].advanced.changes.len()).rev() {
            let change = llm.chats[active].msgs[m].advanced.changes[c].clone();
            let change = undone(llm, settings, change);
            llm.chats[active].msgs[m].advanced.changes[c] = change;
        }
    }
}

/// The reply that asked for picture `id` is still there.
pub fn wanted(llm: &LlmState, id: u64) -> bool {
    pictures(llm).any(|p| p.id == id)
}

/// Picture `id`'s shape and prompt.
pub fn picture_of(llm: &LlmState, id: u64) -> Option<(Shape, String)> {
    pictures(llm).find(|p| p.id == id).map(|p| (p.shape, p.prompt.clone()))
}

fn pictures(llm: &LlmState) -> impl Iterator<Item = &Picture> {
    llm.chats.iter().flat_map(|c| &c.msgs).filter_map(|m| m.advanced.picture.as_ref())
}

/// Picture `id` has come this far. A finished one is shown with its reply.
pub fn set_picture(llm: &mut LlmState, id: u64, state: PictureState) {
    let asked = llm.chats.iter_mut().flat_map(|c| &mut c.msgs).find(|m| m.advanced.picture.as_ref().is_some_and(|p| p.id == id));
    if let Some(m) = asked {
        if let PictureState::Ready(file) = &state {
            m.image = Some(file.clone());
        }
        if let Some(p) = &mut m.advanced.picture {
            p.state = state;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn out(text: &str) -> (String, Lines) {
        take_out(text)
    }

    fn pic(shape: Shape, prompt: &str) -> Option<(Shape, String)> {
        Some((shape, prompt.to_string()))
    }

    #[test]
    fn a_picture_line_is_read_however_it_is_dressed() {
        for (line, shape, prompt) in [
            ("MAKE_IMAGE: [portrait] A fox in the snow.", Shape::Portrait, "A fox in the snow."),
            ("MAKE_IMAGE: A fox in the snow.", Shape::Square, "A fox in the snow."),
            ("- **MAKE_IMAGE:** [Wide] A fox.", Shape::Landscape, "A fox."),
            ("`MAKE_IMAGE: [square] A fox.`", Shape::Square, "A fox."),
            ("MAKE_IMAGE: [A fox in the snow]", Shape::Square, "A fox in the snow"),
            ("MAKE_IMAGE: [photo] A fox.", Shape::Square, "A fox."),
            ("MAKE_IMAGE: [tall] \"A fox.\"", Shape::Portrait, "A fox."),
            // The quotes are the sign's, not the prompt's.
            ("MAKE_IMAGE: \"OPEN\" on a sign that says \"OPEN\"", Shape::Square, "\"OPEN\" on a sign that says \"OPEN\""),
            // Under its tag, as a paragraph of its own.
            ("MAKE_IMAGE: [portrait]\n\nA fox\nin the snow.", Shape::Portrait, "A fox in the snow."),
        ] {
            let (text, lines) = out(&format!("I'll draw it.\n{line}"));
            assert_eq!(lines.picture, pic(shape, prompt), "{line}");
            assert!(text.trim() == "I'll draw it." && lines.settings.is_empty(), "{line}: {text}");
        }
        // What comes after it is the reply's; an empty one asks for nothing;
        // of two, the first.
        let (text, lines) = out("MAKE_IMAGE: A fox.\n*smiles* There.\nMAKE_IMAGE: A dog.");
        assert_eq!((text.as_str(), lines.picture), ("*smiles* There.", pic(Shape::Square, "A fox.")));
        let (text, lines) = out("Hm.\nMAKE_IMAGE: [portrait]\nAPP_SETTING: theme = dark");
        assert!(text == "Hm." && lines.picture.is_none() && lines.settings.len() == 1);
        // A line between two paragraphs leaves the gap between them.
        assert_eq!(out("One.\n\nAPP_SETTING: theme = dark\n\nTwo.").0, "One.\n\nTwo.");
        assert_eq!(out("One.\n\n\nTwo.\nAPP_SETTING: theme = dark").0, "One.\n\n\nTwo.");
        // Talk about pictures is talk.
        let talk = "I could make an image: a fox.\nAPP SETTING: none";
        assert_eq!(out(talk), (talk.to_string(), Lines::default()));
    }

    #[test]
    fn setting_lines_are_read_however_they_are_dressed() {
        let (text, lines) = out(
            "Done!\nAPP_SETTING: theme = liquid glass\n- `APP_SETTING: thumbnail_size=240`\n**APP_SETTING:** [orb_colour]: #ff8800\n\
             APP_SETTING:\nAPP_SETTING: loop_videos",
        );
        assert_eq!(text, "Done!");
        let read: Vec<(&str, &str)> = lines.settings.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        assert_eq!(
            read,
            [("theme", "liquid glass"), ("thumbnail_size", "240"), ("orb_colour", "#ff8800"), ("loop_videos", "")]
        );
        // A model that lists them all changes no more than a few.
        let many = "APP_SETTING: theme = dark\n".repeat(30);
        assert_eq!(out(&many).1.settings.len(), MAX_CHANGES);
    }

    /// They come out with role play's own lines, and are hidden while the
    /// reply is still being written.
    #[test]
    fn the_lines_never_show() {
        let reply = "Here you go!\nMEMORY: [Story] We drew a fox.\nMAKE_IMAGE: [portrait] A fox.\nAPP_SETTING: theme = dark";
        assert_eq!(super::super::strip_memory_lines(reply), "Here you go!");
        let mut text = reply.to_string();
        let d = super::super::extract_directives(&mut text);
        assert_eq!((text.as_str(), d.memories.len()), ("Here you go!", 1));
        assert!(d.advanced.picture.is_some() && d.advanced.settings.len() == 1);
    }

    /// The prompt has the block only with the mode on, says what the reply
    /// may do, and nothing it may not.
    #[test]
    fn the_character_is_told_what_it_can_do() {
        let mut rp = RoleplayState { enabled: true, ai_name: "Mira".into(), user_name: "Andrew".into(), ..Default::default() };
        let mut app = Advanced {
            list: "- theme = dark\n".into(),
            picture_settings: Some(PictureSettings { size: 1024, steps: 8 }),
            turn: true,
            ..Default::default()
        };
        assert!(!rp.advanced, "off until it's switched on");
        assert_eq!(rp.advanced_prompt(&app, false), "");
        rp.advanced = true;
        // Krea 2 isn't the character's until the user switches it on: it's
        // told where, and not how to ask for a picture.
        assert!(!rp.pictures);
        let block = rp.advanced_prompt(&app, false);
        assert!(!block.contains(PICTURE_TAG) && block.contains("Tools menu") && block.contains(SETTING_TAG));
        rp.pictures = true;
        let block = rp.advanced_prompt(&app, false);
        for part in ["Andrew", "Mira's own voice", "- theme = dark", "`MAKE_IMAGE: [portrait] <the prompt>`", "`APP_SETTING: <name> = <value>`"] {
            assert!(block.contains(part), "{part}\n{block}");
        }
        // In the work assistant's card pictures are made its way.
        let card = rp.advanced_prompt(&app, true);
        assert!(!card.contains(PICTURE_TAG) && card.contains(SETTING_TAG));
        // Krea 2 can't: told why, and not how.
        app.no_pictures = Some("Krea 2 isn't downloaded yet.".into());
        let block = rp.advanced_prompt(&app, false);
        assert!(!block.contains(PICTURE_TAG) && block.contains("Krea 2 isn't downloaded yet.") && block.contains(SETTING_TAG));
        // Nothing generates in this build: not a word about it.
        app.picture_settings = None;
        assert!(!rp.advanced_prompt(&app, false).contains("Krea 2"));
        // A reply that can't act is told so, and not how.
        app.turn = false;
        let block = rp.advanced_prompt(&app, false);
        assert!(block.contains("web research") && !block.contains(SETTING_TAG) && !block.contains("theme"));
    }

    /// The whole block leaves room for the character and the chat.
    #[test]
    fn the_block_is_short_enough() {
        let rp = RoleplayState { advanced: true, pictures: true, ..Default::default() };
        let mut app = Advanced { picture_settings: Some(PictureSettings { size: 1024, steps: 8 }), turn: true, ..Default::default() };
        let (mut settings, mut own) = (Settings::default(), RoleplayState::default());
        app.list = app_settings::list(&App { settings: &mut settings, rp: &mut own, picture: app.picture_settings.as_mut() });
        let tokens = crate::pdf::tokens(&rp.advanced_prompt(&app, false));
        println!("{tokens} tokens");
        assert!(tokens < 4000, "{tokens} tokens");
    }
}
