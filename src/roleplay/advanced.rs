//! Role play's Advanced mode (AI Settings → Role play → Session): the
//! character has the run of the app it lives in. It can look through the
//! app's settings and change them when the user wants something fixed, and,
//! once the user switches Krea 2 prompts on for it in the chat's Tools menu
//! ([`RoleplayState::pictures`]), write prompts for Krea 2.
//!
//! It asks for things the way it writes its diary — with a line at the end
//! of a reply, hidden from the user:
//!
//! - `KREA_PROMPT: <the prompt>` — shown under the reply as a prompt, with a
//!   button that takes it to Text to Image. Nothing is made until the user
//!   does so there.
//! - `APP_SETTING: <key> = <value>` — one of the settings it was shown
//!   (src/roleplay/app_settings.rs), changed on the spot, or once the user
//!   allows it.
//! - `APP_MEMORY_ADD: …` and `APP_MEMORY_REMOVE: …` — the regular memories,
//!   once the user has switched those on for it (src/roleplay/regular.rs).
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
use super::regular;
use crate::llm::LlmState;
use crate::settings::Settings;

/// A prompt for Krea 2: `KREA_PROMPT: the prompt`.
pub const PROMPT_TAG: &str = "KREA_PROMPT:";
/// Changes a setting: `APP_SETTING: theme = dark`.
pub const SETTING_TAG: &str = "APP_SETTING:";

/// The tags of Advanced mode's lines.
const TAGS: [&str; 4] = [PROMPT_TAG, SETTING_TAG, regular::ADD_TAG, regular::REMOVE_TAG];

/// The longest prompt taken from a reply (the brief asks for a paragraph).
const MAX_PROMPT_CHARS: usize = 2400;
/// Settings one reply changes at most: more is a model listing them all. (The
/// regular memories have no such limit.)
const MAX_CHANGES: usize = 8;

/// `text` on one line, `most` characters long at most.
pub(super) fn one_line(text: &str, most: usize) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match line.char_indices().nth(most) {
        Some((cut, _)) => line[..cut].trim_end().to_string(),
        None => line,
    }
}

/// What a reply's lines ask for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lines {
    /// A prompt for Krea 2.
    pub prompt: Option<String>,
    /// Setting and value, as written.
    pub settings: Vec<(String, String)>,
    /// Regular memories to add and remove.
    pub memories: Vec<regular::Ask>,
}

impl Lines {
    fn is_empty(&self) -> bool {
        *self == Lines::default()
    }
}

/// What small models dress a line up in: a bullet, bold, code.
fn dressing(c: char) -> bool {
    c.is_whitespace() || matches!(c, '`' | '*' | '-' | '•' | '>')
}

/// The tag `line` opens with, and what follows it.
fn tagged(line: &str) -> Option<(&'static str, &str)> {
    let line = line.trim_start_matches(dressing);
    TAGS.into_iter().find_map(|tag| {
        let rest = line.strip_prefix(tag)?;
        Some((tag, rest.trim_start_matches(['*', '`', ' ']).trim_end_matches(['*', '`', ' ', '\t'])))
    })
}

/// Take Advanced mode's lines out of `text`: what's left of it, and what
/// they ask for. (While a reply streams, only what's left is of use.)
pub fn take_out(text: &str) -> (String, Lines) {
    let mut lines = Lines::default();
    if !TAGS.iter().any(|tag| text.contains(tag)) {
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
            Some((PROMPT_TAG, first)) => {
                let mut prompt = unlabelled(first).to_string();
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
                if lines.prompt.is_none() && prompt.chars().any(char::is_alphabetic) {
                    lines.prompt = Some(prompt);
                }
            }
            Some((tag @ (regular::ADD_TAG | regular::REMOVE_TAG), line)) => {
                // (Said twice, it's meant once.)
                lines.memories.extend(regular::read(tag, line).filter(|ask| !lines.memories.contains(ask)));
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
    regular::tell_apart(&mut lines.memories);
    (kept.join("\n"), lines)
}

/// Any control line, Advanced mode's or role play's own.
fn is_control(line: &str) -> bool {
    tagged(line).is_some() || super::TAGS.iter().any(|tag| line.trim_start().starts_with(tag))
}

/// A prompt without a word in brackets before it ("[portrait] A fox…"), or
/// the brackets around all of it.
fn unlabelled(line: &str) -> &str {
    let line = line.trim();
    match line.strip_prefix('[').and_then(|rest| rest.split_once(']')) {
        Some((word, "")) => word.trim(),
        Some((word, prompt)) if word.len() < 20 => prompt.trim(),
        _ => line,
    }
}

/// `text` without the quotes around all of it — not the ones that belong to
/// words in it (`a sign that reads "OPEN"`).
fn unquoted(text: &str) -> &str {
    let text = text.trim();
    let inside = [('"', '"'), ('“', '”')].iter().find_map(|(open, close)| text.strip_prefix(*open)?.strip_suffix(*close));
    inside.filter(|inside| !inside.contains(['"', '“', '”'])).map_or(text, str::trim)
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
    /// The prompt for Krea 2 it wrote.
    pub prompt: Option<String>,
    pub changes: Vec<Change>,
    /// The regular memories it added and removed.
    pub memories: Vec<regular::Note>,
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
    /// The same for the regular memories: one, or all of the reply's.
    UndoMemory(Option<usize>),
    AllowMemory(Option<usize>),
    DeclineMemory(Option<usize>),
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
    /// The reply being written may use the lines.
    pub turn: bool,
    /// Changes asked for: chat, message, setting, value.
    changes: Vec<(u64, usize, String, String)>,
    clicks: Vec<(u64, usize, Click)>,
    /// The regular memories the reply being written was shown; `None`: it
    /// has nothing to do with them.
    pub regular: Option<regular::Shown>,
    /// What replies want of them: chat, message, and what.
    memories: Vec<(u64, usize, regular::Ask)>,
    /// The pictures of those that were removed.
    forgotten: regular::Pictures,
}

impl Advanced {
    pub fn click(&mut self, chat_id: u64, index: usize, click: Click) {
        self.clicks.push((chat_id, index, click));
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
/// with Advanced mode.
pub fn has_the_krea_switch(llm: &LlmState) -> bool {
    let rp = &llm.roleplay;
    rp.enabled && rp.advanced && !rp.load_failed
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
                 you can't write picture prompts or change settings",
            );
            block.push_str(if self.regular_memories { ", or see the regular memories" } else { "" });
            block.push_str(". If asked to, say so.\n");
            return block;
        }
        if !card && self.pictures {
            block.push_str(&prompts_prompt(user));
        } else if !card {
            block.push_str(&format!(
                "\nPictures: you have no way to make one, and writing prompts for Krea 2, the app's image model, is \
                 switched off for you right now. When {user} asks for a picture (a drawing, a photo, a selfie) or a \
                 prompt, don't play at making it and don't promise it: none would come. Tell {user} plainly that you \
                 can't yet, and that they can let you write one by switching on \"Krea 2 prompts\" in the chat's Tools \
                 menu.\n"
            ));
        }
        block.push_str(&settings_prompt(user, &app.list));
        if let Some(shown) = &app.regular {
            block.push_str(&regular::prompt(user, shown, self.regular_always));
        }
        block
    }
}

/// Goes with the user's newest message while the character writes prompts for
/// Krea 2, and never shows. A stubborn or bored persona otherwise takes the
/// prompt for one more thing to be difficult about: it writes none, or one of
/// something else. It may still say what it likes, and nothing here is about
/// the settings or the memories it may also look after. `picture`: one was
/// sent with the message, which asks for a prompt by itself (`picture_note`).
pub fn work_note(picture: bool) -> String {
    let unasked = if picture { "" } else { " If it doesn't, no such line." };
    format!(
        "[Krea 2 prompts are real work, whatever mood you're in: if this message asks for a picture or a change to \
         one, or says yes to one you offered, write its line, and make it exactly what's asked for, with nothing \
         swapped, left out or added out of spite.{unasked} Joke, sulk or tease in your words as much as you like. \
         (An automatic app note: it isn't part of the conversation, so don't bring it up.)]"
    )
}

/// What goes with a picture the user sends (`said`: their words with it)
/// while the character writes prompts for Krea 2. With the prompt writer a
/// picture alone is enough to get one; a character would only talk about it,
/// whatever its priming says.
pub fn picture_note(said: &str) -> String {
    let line = format!("`{PROMPT_TAG} <the whole prompt that would recreate this picture>`");
    if said.trim().is_empty() {
        format!(
            "[App note — I sent you this picture to get a Krea 2 prompt for it. Say a few words about it as yourself, \
             then end your reply with one line {line}.]"
        )
    } else {
        format!(
            "[App note — There's a picture with this message, and Krea 2 prompts are switched on. Answer me as \
             yourself, then end your reply with one line {line}, with any change I ask for in it. Leave that line out \
             only if I ask for something else to be done with the picture.]"
        )
    }
}

fn prompts_prompt(user: &str) -> String {
    format!(
        "\nPictures — you don't make them yourself: you write prompts for Krea 2, the app's text-to-image model, and \
         {user} makes the picture from yours.\n\
         - When {user} asks for a picture (a drawing, a photo, a selfie, \"show me\") or for a prompt, or says yes to \
         one you offered, end your reply with one line `{PROMPT_TAG} <the prompt>`.\n\
         - When {user} sends you a picture, that asks for a prompt too, even with no words: end your reply with the \
         one that would recreate that picture as faithfully as possible.\n\
         - For a change (\"make it night\"), write the WHOLE prompt again with the change in it.\n\
         - One prompt per reply, and none that {user} didn't ask for in one of these ways: when a moment calls for \
         one, offer it.\n\
         - Krea 2 sees only that prompt. It knows neither of you, nor your story, so never use names: describe \
         everyone in it from scratch, every time — age, build, face, hair, skin, clothes — keeping to how your \
         persona and your diary say they look.\n\
         - The prompt shows up under your reply by itself, with a button that takes it to Text to Image. Say in a \
         few words, in your own voice, that you've written it; leave the prompt out of what you say, and never say \
         that you made, or are making, the picture.\n\
         - Never a sexual picture of anyone who is, or looks, under 18.\n\
         \n\
         How to write the prompt, all of it on that one line:\n\
         {how}\n",
        how = crate::krea_prompt::HOW.replace("what I asked for", &format!("what {user} asked for")),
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
/// shown what it really did (see the module docs). `prompts`, `regular`: it
/// has Krea 2 and the regular memories now — once they're switched off,
/// nothing of what it did with them comes back to it.
pub fn history_lines(did: &Did, prompts: bool, regular: bool) -> String {
    let mut lines = String::new();
    if let Some(prompt) = did.prompt.as_ref().filter(|_| prompts) {
        lines.push_str(&format!("\n{PROMPT_TAG} {prompt}"));
    }
    for c in &did.changes {
        lines.push_str(&format!("\n{SETTING_TAG} {} = {}", c.key, c.to));
    }
    for n in did.memories.iter().filter(|_| regular) {
        lines.push('\n');
        lines.push_str(&n.ask.line());
    }
    lines
}

/// What became of what a reply asked for, when the character wouldn't know:
/// goes with the user's next message.
pub fn outcome(did: &Did) -> Option<String> {
    let mut said = Vec::new();
    for c in &did.changes {
        said.push(match &c.state {
            ChangeState::Done { .. } | ChangeState::Already => continue,
            ChangeState::Asking => format!("I haven't allowed the change to {} yet", c.label),
            ChangeState::Declined => format!("I didn't allow the change to {}", c.label),
            ChangeState::Undone => format!("I undid the change to {}", c.label),
            ChangeState::Refused(why) => format!("{} wasn't changed: {why}", c.label),
        });
    }
    said.extend(regular::outcome(&did.memories));
    if did.cut_short {
        said.push("your reply was cut short, so nothing it asked of the app was done".to_string());
    }
    (!said.is_empty()).then(|| format!("[App note, about your last reply — {}.]", said.join("; ")))
}

/// A reply has ended with `lines`: note what it asks for, and leave it for
/// [`carry_out`]. `complete`: the model ended it itself. `prompts`: it may
/// write prompts for Krea 2 (not in the work assistant's card, which makes
/// pictures its own way).
pub fn asked(
    app: &mut Advanced,
    chat_id: u64,
    index: usize,
    mut lines: Lines,
    complete: bool,
    prompts: bool,
) -> Did {
    let mut did = Did::default();
    if !std::mem::take(&mut app.turn) {
        return did;
    }
    // (A prompt does nothing by itself: one that was cut short is still
    // there to be read.)
    did.prompt = lines.prompt.take().filter(|_| prompts);
    if lines.is_empty() {
        return did;
    }
    if !complete {
        did.cut_short = true;
        return did;
    }
    app.changes.extend(lines.settings.into_iter().map(|(key, value)| (chat_id, index, key, value)));
    app.memories.extend(lines.memories.into_iter().map(|ask| (chat_id, index, ask)));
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
    for (chat_id, index, ask) in std::mem::take(&mut llm.advanced.memories) {
        let app = &mut llm.advanced;
        let whole = app.regular.as_ref().map(|shown| &shown.whole);
        let always = llm.roleplay.regular_always;
        let note = regular::carry_out(&mut llm.memory, &mut app.forgotten, ask, whole, always);
        if let Some(m) = llm.msg_mut(chat_id, index) {
            m.advanced.memories.push(note);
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
            Click::UndoMemory(which) => {
                // (The last first, so each finds what it left.)
                memories(llm, chat_id, index, which, true, regular::undo);
                continue;
            }
            Click::AllowMemory(which) => {
                memories(llm, chat_id, index, which, false, regular::allow);
                continue;
            }
            Click::DeclineMemory(which) => {
                memories(llm, chat_id, index, which, false, |_, _, note| match note.state {
                    regular::State::Asking => regular::Note { state: regular::State::Declined, ..note },
                    _ => note,
                });
                continue;
            }
        };
        if let Some(c) = llm.msg_mut(chat_id, index).and_then(|m| m.advanced.changes.get_mut(i)) {
            *c = new;
        }
    }
}

/// Do `with` to what the message at `index` did with the regular memories:
/// to `which` of its notes, or to all of them (`back`: from the last on).
fn memories(
    llm: &mut LlmState,
    chat_id: u64,
    index: usize,
    which: Option<usize>,
    back: bool,
    with: impl Fn(&mut crate::memory::MemoryStore, &mut regular::Pictures, regular::Note) -> regular::Note,
) {
    let Some(mut notes) = llm.msg_mut(chat_id, index).map(|m| std::mem::take(&mut m.advanced.memories)) else { return };
    let mut order: Vec<usize> = (0..notes.len()).filter(|i| which.is_none_or(|w| w == *i)).collect();
    if back {
        order.reverse();
    }
    for i in order {
        notes[i] = with(&mut llm.memory, &mut llm.advanced.forgotten, notes[i].clone());
    }
    if let Some(m) = llm.msg_mut(chat_id, index) {
        m.advanced.memories = notes;
    }
}

/// What the reply that's done (`now`) and the others in its chat had to do
/// with the regular memories, and what it was shown of them, stays out of what the character writes down for
/// itself (`d`; see [`regular::belongs_there`]).
pub fn keep_apart(rp: &RoleplayState, app: &Advanced, chat: &[crate::llm::ChatMsg], d: &mut super::Directives) {
    use super::{GoalLine, GrowthLine};
    let before: Vec<regular::Ask> = chat
        .iter()
        .flat_map(|m| &m.advanced.memories)
        .filter(|n| !matches!(n.state, regular::State::Refused(_)))
        .map(|n| n.ask.clone())
        .collect();
    // (Without access nothing it asks for goes anywhere else.)
    let now: &[regular::Ask] = if app.turn && app.regular.is_some() { &d.advanced.memories } else { &[] };
    if app.regular.is_none() && before.is_empty() {
        return;
    }
    let names = [rp.ai_display(), rp.user_display()];
    let read = app.regular.as_ref().map(|shown| shown.read.as_slice()).unwrap_or_default();
    let own = |line: &str| !regular::belongs_there(line, now, &before, read, names);
    d.memories.retain(|line| own(line));
    d.goals.retain(|line| match line {
        GoalLine::New(text) => own(text),
        _ => true,
    });
    d.growth.retain(|line| match line {
        GrowthLine::Trait(text) | GrowthLine::PersonaAdd(text) | GrowthLine::PersonaEdit(text) => own(text),
        GrowthLine::TraitGone(_) | GrowthLine::PersonaGone(_) => true,
    });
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
/// back, newest first, so the new reply starts from what the old one did.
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
        let chat_id = llm.chats[active].id;
        memories(llm, chat_id, m, None, true, regular::undo);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn out(text: &str) -> (String, Lines) {
        take_out(text)
    }

    #[test]
    fn a_prompt_line_is_read_however_it_is_dressed() {
        for (line, prompt) in [
            ("KREA_PROMPT: A fox in the snow.", "A fox in the snow."),
            ("- **KREA_PROMPT:** [Wide] A fox.", "A fox."),
            ("`KREA_PROMPT: A fox.`", "A fox."),
            ("KREA_PROMPT: [A fox in the snow]", "A fox in the snow"),
            ("KREA_PROMPT: \"A fox.\"", "A fox."),
            // The quotes are the sign's, not the prompt's.
            ("KREA_PROMPT: \"OPEN\" on a sign that says \"OPEN\"", "\"OPEN\" on a sign that says \"OPEN\""),
            // Under its tag, as a paragraph of its own.
            ("KREA_PROMPT:\n\nA fox\nin the snow.", "A fox in the snow."),
        ] {
            let (text, lines) = out(&format!("Here you are.\n{line}"));
            assert_eq!(lines.prompt.as_deref(), Some(prompt), "{line}");
            assert!(text.trim() == "Here you are." && lines.settings.is_empty(), "{line}: {text}");
        }
        // What comes after it is the reply's; an empty one asks for nothing;
        // of two, the first.
        let (text, lines) = out("KREA_PROMPT: A fox.\n*smiles* There.\nKREA_PROMPT: A dog.");
        assert_eq!((text.as_str(), lines.prompt.as_deref()), ("*smiles* There.", Some("A fox.")));
        let (text, lines) = out("Hm.\nKREA_PROMPT:\nAPP_SETTING: theme = dark");
        assert!(text == "Hm." && lines.prompt.is_none() && lines.settings.len() == 1);
        // A line between two paragraphs leaves the gap between them.
        assert_eq!(out("One.\n\nAPP_SETTING: theme = dark\n\nTwo.").0, "One.\n\nTwo.");
        assert_eq!(out("One.\n\n\nTwo.\nAPP_SETTING: theme = dark").0, "One.\n\n\nTwo.");
        // Talk about prompts is talk.
        let talk = "I could write a Krea prompt: a fox.\nAPP SETTING: none";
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
        let reply = "Here you go!\nMEMORY: [Story] We drew a fox.\nKREA_PROMPT: A fox.\nAPP_SETTING: theme = dark\nAPP_MEMORY_ADD: [A] B: c";
        assert_eq!(super::super::strip_memory_lines(reply), "Here you go!");
        let mut text = reply.to_string();
        let d = super::super::extract_directives(&mut text);
        assert_eq!((text.as_str(), d.memories.len()), ("Here you go!", 1));
        assert!(d.advanced.prompt.is_some() && d.advanced.settings.len() == 1 && d.advanced.memories.len() == 1);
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
        // It writes no prompts until the user switches that on: it's told
        // where, and not how to.
        assert!(!rp.pictures && !rp.regular_memories && !rp.regular_always);
        let block = rp.advanced_prompt(&app, false);
        assert!(!block.contains(PROMPT_TAG) && block.contains("Tools menu") && block.contains(SETTING_TAG));
        rp.pictures = true;
        let block = rp.advanced_prompt(&app, false);
        for part in ["Andrew", "Mira's own voice", "- theme = dark", "`KREA_PROMPT: <the prompt>`", "`APP_SETTING: <name> = <value>`"] {
            assert!(block.contains(part), "{part}\n{block}");
        }
        assert!(block.contains("what Andrew asked for") && !block.contains("what I asked for"));
        // In the work assistant's card pictures are made its way.
        let card = rp.advanced_prompt(&app, true);
        assert!(!card.contains(PROMPT_TAG) && card.contains(SETTING_TAG));
        // The regular memories only when it was given some to look after.
        assert!(!block.contains(regular::ADD_TAG));
        app.regular = Some(regular::Shown { list: "- [Family] Ana\n".into(), ..Default::default() });
        assert!(rp.advanced_prompt(&app, false).contains("- [Family] Ana\n"));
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
