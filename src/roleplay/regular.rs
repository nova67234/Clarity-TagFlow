//! Advanced mode's way to the regular memories: what the app's ordinary AI
//! remembers about the user (`MemoryKind::Main`, src/memory.rs). Off until
//! the user switches it on (AI Settings → Role play → Session → Regular
//! memories); the character is then shown those that may matter for what's
//! being said, and looks after them with two more lines at the end of a
//! reply (see src/roleplay/advanced.rs):
//!
//! - `APP_MEMORY_ADD: [Family] Sister Ana: Lives in Lisbon.` — a new one, or
//!   one of that title written anew.
//! - `APP_MEMORY_REMOVE: [Family] Sister Ana` — or `[Family] all`.
//!
//! As many as it likes, either way: only the reply's own length ends the
//! list. Each waits for the user's Allow, or is done at once
//! ([`RoleplayState::regular_always`](super::RoleplayState::regular_always)),
//! and is noted under the reply with an Undo that puts back exactly what was
//! there, a removed memory's picture too.
//!
//! None of it becomes the character's own: a diary line (or a goal, a trait,
//! a part of its persona) that says what it put in, took out or read there
//! is dropped ([`belongs_there`]), whatever the model was told and wrote
//! anyway.

use super::advanced::one_line;
use crate::album::{self, Taken};
use crate::memory::{self, Memory, MemoryKind, MemoryStore};
use std::collections::{HashMap, HashSet};

/// Adds a regular memory: `APP_MEMORY_ADD: [topic] title: details`.
pub const ADD_TAG: &str = "APP_MEMORY_ADD:";
/// Removes one: `APP_MEMORY_REMOVE: [topic] title`.
pub const REMOVE_TAG: &str = "APP_MEMORY_REMOVE:";

/// Why nothing happens while the user hasn't given the character access.
const OFF: &str = "regular memories are switched off for your character (AI Settings → Role play)";

/// Where a memory goes that names no topic.
const NO_TOPIC: &str = "General";
/// Sizes, in characters, as the memory's own background pass keeps them.
const TOPIC_CHARS: usize = 40;
const TITLE_CHARS: usize = 80;

/// One line's wish.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Ask {
    Add { topic: String, title: String, text: String },
    /// `title`: its title, or "all" for the whole topic.
    Remove { topic: String, title: String },
}

impl Ask {
    /// The line that asks for it (for the history sent back to the model).
    pub fn line(&self) -> String {
        match self {
            Ask::Add { topic, title, text } if text.is_empty() => format!("{ADD_TAG} [{topic}] {title}"),
            Ask::Add { topic, title, text } => format!("{ADD_TAG} [{topic}] {title}: {text}"),
            Ask::Remove { topic, title } => format!("{REMOVE_TAG} [{topic}] {title}"),
        }
    }

    /// The memory's title — or, of a whole topic, the topic.
    pub fn title(&self) -> &str {
        match self {
            Ask::Remove { topic, title } if is_all(title) => topic,
            Ask::Add { title, .. } | Ask::Remove { title, .. } => title,
        }
    }
}

/// Where a wish stands.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum State {
    /// Done. The new memory's number, for one that was added.
    Done { added: Option<u64> },
    /// It's remembered already, or gone already.
    Already,
    /// Waits for the user to allow it.
    Asking,
    Declined,
    Undone,
    /// It couldn't be: why.
    Refused(String),
}

/// A wish, as it's noted under the reply.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Note {
    pub ask: Ask,
    /// The memories it rewrites or removes, as they were, each with its
    /// topic: what the note shows, and what Undo puts back.
    pub was: Vec<(String, Memory)>,
    pub state: State,
}

/// What the character is shown of the regular memories for one reply.
#[derive(Clone, Debug, Default)]
pub struct Shown {
    pub list: String,
    /// The ones it sees whole (by number): only those may be written anew;
    /// of the others it would lose what it wasn't shown.
    pub whole: HashSet<u64>,
    /// Title and details of each.
    pub read: Vec<(String, String)>,
}

impl Shown {
    pub fn of(store: &MemoryStore, said: &[(&str, f32)]) -> Shown {
        let (list, shown) = store.character_brief(said);
        Shown {
            list,
            whole: shown.iter().filter(|(_, whole)| *whole).map(|(m, _)| m.id).collect(),
            read: shown.iter().map(|(m, _)| (m.title.clone(), m.text.clone())).collect(),
        }
    }
}

/// Pictures of memories that were removed, by the memory's number: Undo puts
/// them back in the album. (Kept in memory only, still encrypted: a removed
/// memory leaves nothing on the disk.)
pub type Pictures = HashMap<u64, Taken>;

fn is_all(title: &str) -> bool {
    matches!(memory::normalize(title).as_str(), "all" | "everything") || title.trim() == "*"
}

/// `text` as one clean line, without what small models put around it.
fn bare(text: &str, most: usize) -> String {
    let text = text.trim().trim_matches(['"', '“', '”', '`', '*', '<', '>']);
    memory::sanitize(&memory::cut(&one_line(text, usize::MAX), most))
}

/// What the line after `tag` asks for, if anything.
pub fn read(tag: &str, line: &str) -> Option<Ask> {
    let (topic, rest) = match line.trim().strip_prefix('[').and_then(|rest| rest.split_once(']')) {
        // All of it in the brackets: no topic, then.
        Some((all, after)) if after.trim().is_empty() && tag == ADD_TAG => (None, all),
        Some((topic, rest)) => (Some(topic), rest),
        None => (None, line),
    };
    let rest = rest.trim().trim_start_matches([':', '=']).trim();
    let topic = topic.map(|t| bare(t, TOPIC_CHARS)).unwrap_or_default();
    if tag == REMOVE_TAG {
        let title = bare(rest, memory::MEMORY_TEXT);
        return (!title.is_empty()).then_some(Ask::Remove { topic, title });
    }
    let (title, text) = match headed(rest) {
        Some((title, text)) => (bare(title, TITLE_CHARS), bare(text, memory::MEMORY_TEXT)),
        None => (bare(&super::title_from(rest), TITLE_CHARS), bare(rest, memory::MEMORY_TEXT)),
    };
    let worded = |s: &str| s.chars().any(char::is_alphanumeric);
    (worded(&title) && worded(&text)).then_some(Ask::Add { topic, title, text })
}

/// Small models give a whole list of facts one title ("General facts"): then
/// each goes by its own first words instead, or they would take each other's
/// place.
pub fn tell_apart(asks: &mut [Ask]) {
    let titles: Vec<String> = asks
        .iter()
        .filter_map(|ask| match ask {
            Ask::Add { topic, title, .. } => Some(memory::normalize(&format!("{topic} {title}"))),
            Ask::Remove { .. } => None,
        })
        .collect();
    for ask in asks {
        if let Ask::Add { topic, title, text } = ask {
            let own = memory::normalize(&format!("{topic} {title}"));
            if titles.iter().filter(|t| **t == own).count() > 1 {
                *title = bare(&super::title_from(text), TITLE_CHARS);
            }
        }
    }
}

/// `Sister Ana: Lives in Lisbon.` as its title and its details.
fn headed(line: &str) -> Option<(&str, &str)> {
    let (at, len) = [": ", " = ", " — ", " – ", " - "]
        .iter()
        .filter_map(|sep| line.find(sep).map(|at| (at, sep.len())))
        .min_by_key(|(at, _)| *at)?;
    let (title, text) = (line[..at].trim(), line[at + len..].trim());
    // (A colon far into a sentence belongs to the sentence.)
    (!title.is_empty() && !text.is_empty() && title.chars().count() <= TITLE_CHARS).then_some((title, text))
}

/// Do what `ask` wants, or note that it waits for the user (`always` off),
/// or why it can't be. `whole`: the memories the character saw whole;
/// `None`: it has no access.
pub fn carry_out(
    store: &mut MemoryStore,
    pictures: &mut Pictures,
    ask: Ask,
    whole: Option<&HashSet<u64>>,
    always: bool,
) -> Note {
    let refused = |ask: Ask, why: &str| Note { ask, was: Vec::new(), state: State::Refused(why.to_string()) };
    let Some(whole) = whole else { return refused(ask, OFF) };
    if store.load_failed {
        return refused(ask, "your regular memories can't be read on this PC");
    }
    let note = match ask {
        Ask::Add { topic, title, text } => {
            // Under the topic it names; naming none, where that title is.
            let named = if topic.is_empty() { None } else { Some(topic.as_str()) };
            let there = store.titled(named, &title).map(|(t, m)| (t.to_string(), m.clone()));
            let topic = match &there {
                Some((topic, _)) => topic.clone(),
                None if topic.is_empty() => NO_TOPIC.to_string(),
                None => topic,
            };
            if [&topic, &title, &text, &format!("{title} {text}")].iter().any(|s| memory::looks_secret(s)) {
                // (Not a word of it in the note.)
                let ask = Ask::Add { topic, title: "This".into(), text: String::new() };
                return refused(ask, "it looks like a password or a key, and those are never kept");
            }
            if store.contains_text(&text) {
                return Note { ask: Ask::Add { topic, title, text }, was: Vec::new(), state: State::Already };
            }
            match there {
                Some((topic, m)) if whole.contains(&m.id) => {
                    let ask = Ask::Add { topic: topic.clone(), title: m.title.clone(), text };
                    Note { ask, was: vec![(topic, m)], state: State::Asking }
                }
                // Not shown whole: kept beside it, and nothing is lost.
                Some(_) => {
                    let title = store.unique_title(&topic, &title);
                    Note { ask: Ask::Add { topic, title, text }, was: Vec::new(), state: State::Asking }
                }
                None => Note { ask: Ask::Add { topic, title, text }, was: Vec::new(), state: State::Asking },
            }
        }
        Ask::Remove { topic, title } => {
            let was = found(store, &topic, &title);
            let Some((first, m)) = was.first() else {
                return refused(Ask::Remove { topic, title }, "there's no such memory");
            };
            let all = was.len() > 1 || is_all(&title);
            let title = if all { "all".to_string() } else { m.title.clone() };
            Note { ask: Ask::Remove { topic: first.clone(), title }, was, state: State::Asking }
        }
    };
    if always { allow(store, pictures, note) } else { note }
}

/// The memories a removal means, each with its topic.
fn found(store: &MemoryStore, topic: &str, title: &str) -> Vec<(String, Memory)> {
    let named = if topic.is_empty() { None } else { Some(topic) };
    // Its title — or the whole line as it was listed, details and all.
    let one = store.titled(named, title).or_else(|| store.titled(named, headed(title)?.0));
    if let Some((topic, m)) = one {
        return vec![(topic.to_string(), m.clone())];
    }
    match named.and_then(|name| store.find_topic(name)) {
        Some(ti) if is_all(title) => {
            let t = &store.topics[ti];
            t.memories.iter().map(|m| (t.name.clone(), m.clone())).collect()
        }
        _ => Vec::new(),
    }
}

/// The user (or "Always allow") says yes to a note that waits.
pub fn allow(store: &mut MemoryStore, pictures: &mut Pictures, mut note: Note) -> Note {
    if note.state != State::Asking {
        return note;
    }
    match &mut note.ask {
        Ask::Add { topic, title, text } => {
            // One it was to rewrite may be gone or changed since it asked:
            // then this goes beside it.
            let same = note.was.iter().all(|(_, m)| store.numbered(m.id).is_some_and(|(_, now)| now.text == m.text));
            if note.was.is_empty() || !same {
                note.was.clear();
                *title = store.unique_title(topic, title);
            }
            let rewritten = !note.was.is_empty();
            note.state = match store.add_entry(topic, title, text, true, None) {
                Some((_, id)) => State::Done { added: (!rewritten).then_some(id) },
                None => State::Refused("it couldn't be saved".into()),
            };
        }
        Ask::Remove { .. } => {
            // Exactly those it named then, as they are now.
            let mut gone = Vec::new();
            for (_, m) in &note.was {
                let Some((ti, topic)) = store.numbered(m.id).map(|(ti, _)| (ti, store.topics[ti].name.clone())) else {
                    continue;
                };
                if let Some(m) = store.delete(ti, m.id) {
                    if let Some(taken) = m.image.as_deref().and_then(|name| album::take(MemoryKind::Main, name)) {
                        pictures.insert(m.id, taken);
                    }
                    gone.push((topic, m));
                }
            }
            note.state = if gone.is_empty() { State::Already } else { State::Done { added: None } };
            note.was = gone;
        }
    }
    note
}

/// Take back what a note did.
pub fn undo(store: &mut MemoryStore, pictures: &mut Pictures, mut note: Note) -> Note {
    let State::Done { added } = note.state else { return note };
    if let Some(id) = added
        && let Some((ti, _)) = store.numbered(id)
    {
        store.delete(ti, id);
    }
    for (topic, m) in &note.was {
        let mut m = m.clone();
        if let Some(taken) = pictures.remove(&m.id)
            && let Some(name) = &m.image
        {
            m.image = album::put_back(MemoryKind::Main, name, &taken);
        }
        store.put_back(topic, m);
    }
    note.state = State::Undone;
    note
}

/// What became of the wishes, for the character's next reply: how many wait,
/// weren't allowed or were taken back, and what couldn't be done — never
/// what the memories say.
pub fn outcome(notes: &[Note]) -> Vec<String> {
    let count = |state: State| notes.iter().filter(|n| n.state == state).count();
    let changes = |n: usize| if n == 1 { "1 change".to_string() } else { format!("{n} changes") };
    let mut said = Vec::new();
    match count(State::Asking) {
        0 => {}
        n => said.push(format!("I haven't allowed {} to my regular memories yet", changes(n))),
    }
    match count(State::Declined) {
        0 => {}
        n => said.push(format!("I didn't allow {} to my regular memories", changes(n))),
    }
    match count(State::Undone) {
        0 => {}
        n => said.push(format!("I took back {} to my regular memories", changes(n))),
    }
    // (The first few: thirty lines naming nothing there would say the same.)
    for n in notes.iter().filter(|n| matches!(n.state, State::Refused(_))).take(3) {
        let State::Refused(why) = &n.state else { continue };
        let what = if matches!(n.ask, Ask::Add { .. }) { "added to" } else { "removed from" };
        said.push(format!("\"{}\" wasn't {what} my regular memories: {why}", n.ask.title()));
    }
    said
}

/// Words a diary line tells a fact with, which say nothing about the fact.
const TELLING: &str = "mentioned told tells named called shared talked spoke asked asks learned learnt knows knew \
                       listed says explained reminded showed name names";

/// The words of `text` that say something, without `names` (the character's
/// and the user's are in most lines).
fn words(text: &str, names: &HashSet<String>) -> HashSet<String> {
    memory::terms(text).into_iter().filter(|w| !names.contains(w)).collect()
}

/// How much of `a` is in `b`, 0 to 1.
fn share(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    if a.is_empty() { 0.0 } else { a.intersection(b).count() as f32 / a.len() as f32 }
}

/// `line` — something the character wrote into its own diary, goals, traits
/// or persona — is about the regular memories, so it stays out: it speaks of
/// them, or says what this same reply (`now`) or an earlier one (`before`)
/// put in or took out, or what it `read` there. Except for this reply's, it
/// has to say hardly anything else: the story may well come back to someone
/// who's in there.
pub fn belongs_there(line: &str, now: &[Ask], before: &[Ask], read: &[(String, String)], names: [&str; 2]) -> bool {
    let low = line.to_lowercase();
    if ["regular memor", "ordinary memor", "regular ai", "ordinary ai", "app_memory"].iter().any(|w| low.contains(w)) {
        return true;
    }
    let names: HashSet<String> = names.iter().chain([&TELLING]).flat_map(|n| memory::terms(n)).collect();
    let line = words(super::parse_memory_line(line).1, &names);
    let of = |ask: &Ask| match ask {
        Ask::Add { title, text, .. } => words(&format!("{title} {text}"), &names),
        Ask::Remove { .. } => words(ask.title(), &names),
    };
    now.iter().map(of).any(|there| share(&line, &there) >= 0.6 || share(&there, &line) >= 0.6)
        || before.iter().map(of).any(|there| share(&line, &there) >= 0.75)
        || {
            // One line may tell of several it read: those whose title it has
            // all of, together.
            let told = read.iter().filter(|(title, _)| share(&words(title, &names), &line) == 1.0);
            let told = told.flat_map(|(title, text)| words(&format!("{title} {text}"), &names)).collect();
            share(&line, &told) >= 0.75
                || read.iter().any(|(title, text)| share(&line, &words(&format!("{title} {text}"), &names)) >= 0.75)
        }
}

/// The priming's block about them, after the app's settings. `always`: what
/// it asks for is done at once.
pub fn prompt(user: &str, shown: &Shown, always: bool) -> String {
    let done = if always {
        format!("It's done at once, and shown to {user} under your reply with a button to undo it: say in a few words what you did.")
    } else {
        format!(
            "The app then shows {user} an Allow button under your reply, and nothing is added or removed until they \
             click it — so don't ask first in words: write the lines, and say they're waiting for their click."
        )
    };
    format!(
        "\n{user}'s regular memories — what the app's ordinary AI remembers about {user}'s real life. They have \
         nothing to do with your story:\n\
         {list}\
         \n\
         Looking after them:\n\
         - They are {user}'s, not yours. Use them when they help, and answer from them when {user} asks what's in \
         them; never act as if you had lived them, and never make one up.\n\
         - Add one by ending your reply with a line `{ADD_TAG} [<topic>] <title>: <details>` — the topic it belongs \
         to (one from above only if it really fits, or a new one like Health, Home or Hobbies), a short title of \
         its own saying what it's about, and the fact in a plain sentence or two that calls {user} \"the user\". For \
         example `{ADD_TAG} [Family] Sister Ana: The user's sister Ana lives in Lisbon.`\n\
         - Remove one with a line `{REMOVE_TAG} [<topic>] <title>`, both exactly as listed above — or everything \
         in a topic with `{REMOVE_TAG} [<topic>] all`.\n\
         - One line for each, and as many as it takes: there is no limit. To change one, add it again under the \
         same topic and title, with its details written out whole.\n\
         - Add what {user} asks you to save, and what they tell you about their real life that will still matter \
         later: people, work, plans, likes and dislikes. Remove what they ask you to, and what they say isn't true \
         any more. Nothing from your story goes in, nothing about you or the two of you, and no passwords or keys.\n\
         - Saying it doesn't do it: only the lines do. {done}\n\
         - They never go in your diary. What you read, add or remove here gets no `{diary}` line, and neither does \
         having done it.\n\
         - These lines are invisible to {user} too: never mention them.\n",
        list = shown.list,
        diary = super::MEMORY_TAG,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add(topic: &str, title: &str, text: &str) -> Ask {
        Ask::Add { topic: topic.into(), title: title.into(), text: text.into() }
    }

    fn remove(topic: &str, title: &str) -> Ask {
        Ask::Remove { topic: topic.into(), title: title.into() }
    }

    /// Every memory, as `topic/title: details`, in order.
    fn all(store: &MemoryStore) -> Vec<String> {
        let mut all: Vec<String> = store
            .topics
            .iter()
            .flat_map(|t| t.memories.iter().map(move |m| format!("{}/{}: {}", t.name, m.title, m.text)))
            .collect();
        all.sort();
        all
    }

    fn some(store: &mut MemoryStore) -> HashSet<u64> {
        [
            ("Family", "Sister Ana", "Lives in Lisbon."),
            ("Family", "Brother Tom", "Plays the drums."),
            ("Work", "Job", "Works as a nurse."),
        ]
        .into_iter()
        .map(|(topic, title, text)| store.add(topic, title, text).unwrap().1)
        .collect()
    }

    #[test]
    fn lines_are_read_however_they_are_written() {
        for (line, ask) in [
            ("[Family] Sister Ana: Lives in Lisbon.", Some(add("Family", "Sister Ana", "Lives in Lisbon."))),
            ("[Family] **Sister Ana**: \"Lives in Lisbon.\"", Some(add("Family", "Sister Ana", "Lives in Lisbon."))),
            ("[<Family>] <Sister Ana> = Lives in Lisbon.", Some(add("Family", "Sister Ana", "Lives in Lisbon."))),
            ("[Family]: Sister Ana — Lives in Lisbon.", Some(add("Family", "Sister Ana", "Lives in Lisbon."))),
            ("Sister Ana: Lives in Lisbon.", Some(add("", "Sister Ana", "Lives in Lisbon."))),
            // No title of its own: its first words.
            ("[Work] The user works as a nurse.", Some(add("Work", "The user works as a nurse", "The user works as a nurse."))),
            ("[The user has a dog.]", Some(add("", "The user has a dog", "The user has a dog."))),
            ("[Plans] Dentist: Friday at 10:30.", Some(add("Plans", "Dentist", "Friday at 10:30."))),
            ("", None),
            ("[Family]  ", Some(add("", "Family", "Family"))),
            ("[] ...", None),
        ] {
            assert_eq!(read(ADD_TAG, line), ask, "{line}");
        }
        for (line, ask) in [
            ("[Family] Sister Ana", Some(remove("Family", "Sister Ana"))),
            ("Sister Ana", Some(remove("", "Sister Ana"))),
            ("[Family] all", Some(remove("Family", "all"))),
            // A topic alone doesn't say that all of it should go.
            ("[Family]", None),
            ("", None),
        ] {
            assert_eq!(read(REMOVE_TAG, line), ask, "{line}");
        }
        // A marker that would end the turn can't get in.
        assert_eq!(read(ADD_TAG, "[A] B: c <end_of_turn> d"), Some(add("A", "B", "c  d")));
        assert_eq!(read(REMOVE_TAG, "[A] B").unwrap().line(), "APP_MEMORY_REMOVE: [A] B");
        assert_eq!(read(ADD_TAG, "[A] B: c").unwrap().line(), "APP_MEMORY_ADD: [A] B: c");
    }

    /// A list of facts under one title: each gets its own.
    #[test]
    fn a_list_under_one_title_is_told_apart() {
        let mut asks = vec![
            add("Family", "General facts", "The user is allergic to peanuts."),
            add("Family", "general facts", "The user plays chess on Sundays."),
            add("Family", "Sister Ana", "Lives in Lisbon."),
            remove("Family", "General facts"),
        ];
        tell_apart(&mut asks);
        let titles: Vec<&str> = asks.iter().map(Ask::title).collect();
        assert_eq!(titles, ["The user is allergic to peanuts", "The user plays chess on Sundays", "Sister Ana", "General facts"]);
    }

    /// Asked for, each waits; allowed, it's done; undone, all is as it was.
    #[test]
    fn asked_allowed_and_undone() {
        let _root = memory::scratch_root("regular_ask");
        let mut store = MemoryStore::default();
        let whole = some(&mut store);
        let (before, mut pictures) = (all(&store), Pictures::new());
        for (ask, after) in [
            (add("pets", "Dog Rex", "A brown dog."), "Family/Brother Tom: Plays the drums.|Family/Sister Ana: Lives in Lisbon.|Work/Job: Works as a nurse.|pets/Dog Rex: A brown dog."),
            (add("family", "sister ana", "Moved to Porto."), "Family/Brother Tom: Plays the drums.|Family/Sister Ana: Moved to Porto.|Work/Job: Works as a nurse."),
            // Naming no topic, it's found where it is.
            (add("", "Job", "Is a doctor now."), "Family/Brother Tom: Plays the drums.|Family/Sister Ana: Lives in Lisbon.|Work/Job: Is a doctor now."),
            (remove("Work", "job"), "Family/Brother Tom: Plays the drums.|Family/Sister Ana: Lives in Lisbon."),
            (remove("Family", "Sister Ana: Lives in Lisbon."), "Family/Brother Tom: Plays the drums.|Work/Job: Works as a nurse."),
            (remove("Family", "all"), "Work/Job: Works as a nurse."),
        ] {
            let note = carry_out(&mut store, &mut pictures, ask.clone(), Some(&whole), false);
            assert!(note.state == State::Asking && all(&store) == before, "{ask:?}: {note:?}");
            let note = allow(&mut store, &mut pictures, note);
            assert!(matches!(note.state, State::Done { .. }), "{ask:?}: {note:?}");
            assert_eq!(all(&store).join("|"), after, "{ask:?}");
            let note = undo(&mut store, &mut pictures, note);
            assert_eq!((note.state.clone(), all(&store)), (State::Undone, before.clone()), "{ask:?}");
            // Again does nothing more.
            let note = undo(&mut store, &mut pictures, note);
            let note = allow(&mut store, &mut pictures, note);
            assert_eq!((note.state, all(&store)), (State::Undone, before.clone()));
        }
        // What's undone is on the disk, too.
        assert_eq!(all(&MemoryStore::load(MemoryKind::Main)), before);
    }

    /// "Always allow" does it at once, however many there are.
    #[test]
    fn there_is_no_limit() {
        let _root = memory::scratch_root("regular_many");
        let (mut store, mut pictures) = (MemoryStore::default(), Pictures::new());
        let mut notes = Vec::new();
        for i in 0..60 {
            let ask = add(&format!("Topic {}", i % 4), &format!("Thing {i}"), &format!("The user has thing number {i}."));
            notes.push(carry_out(&mut store, &mut pictures, ask, Some(&HashSet::new()), true));
        }
        assert!(notes.iter().all(|n| matches!(n.state, State::Done { added: Some(_) })));
        assert_eq!(all(&store).len(), 60);
        for i in 0..60 {
            let ask = remove(&format!("Topic {}", i % 4), &format!("Thing {i}"));
            notes.push(carry_out(&mut store, &mut pictures, ask, Some(&HashSet::new()), true));
        }
        assert!(store.is_empty() && notes.iter().all(|n| matches!(n.state, State::Done { .. })));
    }

    #[test]
    fn what_it_cannot_do_says_why() {
        let _root = memory::scratch_root("regular_refused");
        let mut store = MemoryStore::default();
        let whole = some(&mut store);
        let (before, mut pictures) = (all(&store), Pictures::new());
        let mut ask = |ask: Ask, whole: Option<&HashSet<u64>>| carry_out(&mut store, &mut pictures, ask, whole, true);
        let why = |n: &Note| matches!(&n.state, State::Refused(why) if !why.is_empty());
        // No access.
        assert!(why(&ask(add("Family", "Cat", "Has a cat."), None)) && why(&ask(remove("Work", "Job"), None)));
        // Nothing there by that name — never something else instead.
        assert!(why(&ask(remove("Family", "Uncle Bob"), Some(&whole))) && why(&ask(remove("Pets", "all"), Some(&whole))));
        assert!(why(&ask(remove("", "all"), Some(&whole))));
        // A secret, which the note doesn't repeat.
        let note = ask(add("Home", "Wifi", "The wifi password is hunter2."), Some(&whole));
        assert!(why(&note) && !format!("{note:?}").contains("hunter2"), "{note:?}");
        // What's there already.
        assert_eq!(ask(add("Family", "Ana", "lives in lisbon"), Some(&whole)).state, State::Already);
        assert_eq!(all(&store), before);
    }

    /// One it wasn't shown whole isn't written over, and neither is one that
    /// changed while the user was asked.
    #[test]
    fn nothing_is_lost_to_a_rewrite() {
        let _root = memory::scratch_root("regular_beside");
        let mut store = MemoryStore::default();
        let whole = some(&mut store);
        let mut pictures = Pictures::new();
        carry_out(&mut store, &mut pictures, add("Family", "Sister Ana", "Has a dog."), Some(&HashSet::new()), true);
        assert!(all(&store).contains(&"Family/Sister Ana: Lives in Lisbon.".to_string()));
        assert!(all(&store).contains(&"Family/Sister Ana (2): Has a dog.".to_string()));

        let note = carry_out(&mut store, &mut pictures, add("Work", "Job", "Is a doctor."), Some(&whole), false);
        let (ti, id) = store.titled(Some("Work"), "Job").map(|(_, m)| (store.numbered(m.id).unwrap().0, m.id)).unwrap();
        store.update(ti, id, "Job", "Works nights as a nurse.");
        let note = allow(&mut store, &mut pictures, note);
        assert!(all(&store).contains(&"Work/Job: Works nights as a nurse.".to_string()));
        assert!(all(&store).contains(&"Work/Job (2): Is a doctor.".to_string()));
        undo(&mut store, &mut pictures, note);
        assert!(!all(&store).iter().any(|m| m.contains("doctor")) && all(&store).iter().any(|m| m.contains("nights")));
    }

    /// A memory's picture goes with it, off the disk, and Undo brings it back.
    #[test]
    fn a_picture_goes_and_comes_back() {
        let root = memory::scratch_root("regular_picture");
        let file = memory::root().join("cat.png");
        std::fs::write(&file, b"a cat").unwrap();
        let name = album::save(MemoryKind::Main, &file, "It's lovely.").unwrap();
        let (mut store, mut pictures) = (MemoryStore::default(), Pictures::new());
        store.add_entry("Pictures", "The cat", "A cat.", true, Some(name.clone())).unwrap();
        let note = carry_out(&mut store, &mut pictures, remove("Pictures", "all"), Some(&HashSet::new()), true);
        assert!(store.is_empty() && album::load(MemoryKind::Main, &name).is_none());
        // Another picture took its place meanwhile.
        std::fs::write(&file, b"a dog").unwrap();
        assert_eq!(album::save(MemoryKind::Main, &file, "A good dog.").unwrap(), name);
        undo(&mut store, &mut pictures, note);
        let back = store.titled(None, "The cat").unwrap().1.image.clone().unwrap();
        assert!(back != name && pictures.is_empty());
        assert_eq!(std::fs::read(album::load(MemoryKind::Main, &back).unwrap()).unwrap(), b"a cat");
        assert_eq!(album::why(MemoryKind::Main, &back).as_deref(), Some("It's lovely."));
        assert_eq!(std::fs::read(album::load(MemoryKind::Main, &name).unwrap()).unwrap(), b"a dog");
        drop(root);
    }

    /// What went into the regular memories stays out of the character's own;
    /// the story doesn't.
    #[test]
    fn it_never_becomes_the_characters_own() {
        let names = ["Mira", "Andrew"];
        let now = [add("Family", "Sister Ana", "The user's sister Ana lives in Lisbon with two kids.")];
        for line in [
            "[Facts] Andrew's sister Ana lives in Lisbon.",
            "[Facts] Andrew told me that his sister is called Ana, and that she lives in Lisbon with her two kids.",
            "[Permissions] Andrew lets me look after his regular memories.",
            "[Story] I saved something for the ordinary AI.",
        ] {
            assert!(belongs_there(line, &now, &[], &[], names), "{line}");
        }
        for line in [
            "[Feelings] Andrew kissed me by the lake, and I knew that I love him.",
            "[Names] Andrew said I may call him Drew from now on.",
        ] {
            assert!(!belongs_there(line, &now, &[], &[], names), "{line}");
        }
        // Removed ones as well: that they were there isn't its to keep.
        assert!(belongs_there("[Story] Andrew asked me to forget his old job.", &[remove("Work", "Old job")], &[], &[], names));
        // Later on: said again, it stays out; a story with her in it doesn't.
        assert!(belongs_there("[Facts] His sister Ana lives in Lisbon.", &[], &now, &[], names));
        let visit = "[Story] We sailed to Lisbon through a storm to visit Ana, and she taught me to dance on the harbour wall.";
        assert!(!belongs_there(visit, &[], &now, &[], names));
        assert!(!belongs_there("[Facts] Andrew's favourite colour is green.", &[], &[add("Likes", "Favourite colour", "Blue.")], &[], names));
        assert!(!belongs_there("[Facts] Andrew's sister Ana lives in Lisbon.", &[], &[], &[], names));
        // The same for what it only read there: one, or several in a line.
        let read = [
            ("Sister Ana".to_string(), "The user's sister Ana lives in Lisbon.".to_string()),
            ("Brother Tom".to_string(), "The user's brother Tom plays the drums.".to_string()),
        ];
        for line in [
            "[Names] Andrew mentioned his brother Tom and his sister Ana.",
            "[Facts] Andrew has a brother named Tom who plays the drums.",
            "[Facts] Andrew has a sister named Ana who lives in Lisbon.",
        ] {
            assert!(belongs_there(line, &[], &[], &read, names), "{line}");
        }
        for line in [visit, "[Feelings] Andrew gave me a hug.", "[Promises] Andrew promised me that we'll play a duet on the drums at midnight."] {
            assert!(!belongs_there(line, &[], &[], &read, names), "{line}");
        }
    }

    #[test]
    fn it_is_told_what_became_of_them() {
        let note = |ask: Ask, state: State| Note { ask, was: Vec::new(), state };
        let ana = || add("Family", "Sister Ana", "Lives in Lisbon.");
        assert!(outcome(&[note(ana(), State::Done { added: Some(1) }), note(ana(), State::Already)]).is_empty());
        let said = outcome(&[
            note(ana(), State::Asking),
            note(ana(), State::Asking),
            note(ana(), State::Declined),
            note(ana(), State::Undone),
            note(remove("Family", "Uncle Bob"), State::Refused("there's no such memory".into())),
        ]);
        assert_eq!(
            said,
            [
                "I haven't allowed 2 changes to my regular memories yet",
                "I didn't allow 1 change to my regular memories",
                "I took back 1 change to my regular memories",
                "\"Uncle Bob\" wasn't removed from my regular memories: there's no such memory",
            ]
        );
    }

    #[test]
    fn the_prompt_says_how_and_what_happens() {
        let shown = Shown { list: "- [Family] Sister Ana: Lives in Lisbon.\n".into(), ..Default::default() };
        let (ask, always) = (prompt("Andrew", &shown, false), prompt("Andrew", &shown, true));
        for block in [&ask, &always] {
            assert!(block.contains(&shown.list) && block.contains(ADD_TAG) && block.contains(REMOVE_TAG));
            assert!(block.contains("no limit") && block.contains("`MEMORY:`"));
        }
        assert!(ask.contains("Allow button") && !always.contains("Allow button") && always.contains("undo"));
        println!("{} tokens", crate::pdf::tokens(&ask));
    }
}
