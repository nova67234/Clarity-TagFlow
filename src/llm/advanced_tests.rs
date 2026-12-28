//! Role play's Advanced mode, end to end but for the model: a test answers
//! in its place, and looks at what it was asked, what became of what it
//! wrote, and what the app was left like.

use super::*;
use crate::roleplay::advanced::{self, ChangeState, Click};
use crate::roleplay::app_settings::PictureSettings;
use crate::roleplay::regular::{Ask, State};
use crate::settings::Settings;
use crate::theme::Theme;

/// A chat with a character in Advanced mode, and Krea 2 prompts switched on.
#[allow(clippy::field_reassign_with_default)] // it has a Drop of its own
fn app() -> (LlmState, Settings) {
    let _ = std::fs::remove_file(crate::roleplay::test_store_path());
    let mut llm = LlmState::default();
    llm.asked_in_test = Some(Vec::new());
    llm.installed = true;
    llm.roleplay = crate::roleplay::RoleplayState {
        enabled: true,
        ai_name: "Mira".into(),
        user_name: "Andrew".into(),
        advanced: true,
        pictures: true,
        ..Default::default()
    };
    llm.advanced.picture_settings = Some(PictureSettings { size: 1024, steps: 8 });
    (llm, Settings::default())
}

/// The user says `text`, as the input card sends it.
fn say(llm: &mut LlmState, settings: &mut Settings, text: &str) {
    advanced::refresh(llm, settings);
    llm.draft = text.into();
    llm.send_draft(&egui::Context::default());
    assert!(llm.running, "{:?}", llm.run_err);
}

/// The model writes `text`, and what it asks for is carried out.
fn answer(llm: &mut LlmState, settings: &mut Settings, text: &str) {
    let reply = llm.asked_in_test.as_ref().unwrap().last().unwrap().reply.clone();
    reply.send(Msg::Token(text.to_string())).unwrap();
    reply.send(Msg::Done(Ok(()))).unwrap();
    llm.poll(&egui::Context::default());
    advanced::carry_out(llm, settings);
}

/// What the model was last asked: its priming, and the turns after it.
fn asked(llm: &LlmState) -> (String, Vec<String>) {
    let asked = llm.asked_in_test.as_ref().unwrap().last().unwrap();
    (asked.msgs[0].text.clone(), asked.msgs[asked.pinned..].iter().map(|m| m.text.clone()).collect())
}

fn msgs(llm: &LlmState) -> &[ChatMsg] {
    &llm.chats[llm.active_chat].msgs
}

fn states(llm: &LlmState, index: usize) -> Vec<ChangeState> {
    msgs(llm)[index].advanced.changes.iter().map(|c| c.state.clone()).collect()
}

fn click(llm: &mut LlmState, settings: &mut Settings, index: usize, click: Click) {
    let chat = llm.chats[llm.active_chat].id;
    llm.advanced.click(chat, index, click);
    advanced::carry_out(llm, settings);
}

/// Asked to fix something, the character sees the settings and changes
/// one; it's told next time what it did, and what the user undid.
#[test]
fn it_sees_the_settings_and_changes_them() {
    if !BUILT_WITH_LLM {
        return;
    }
    let (mut llm, mut settings) = app();
    settings.theme = Theme::Dark;
    say(&mut llm, &mut settings, "the app is too dark, and the pictures in the list are tiny");
    let (primer, _) = asked(&llm);
    assert!(primer.contains("[Role play]") && primer.contains("- theme = dark [") && primer.contains("KREA_PROMPT:"));
    answer(
        &mut llm,
        &mut settings,
        "Let me brighten things up!\nAPP_SETTING: theme = light\nAPP_SETTING: thumbnail_size = 340\nAPP_SETTING: sparkle = on",
    );
    assert!(settings.theme == Theme::Light && settings.thumbnail_size == 340.0);
    assert_eq!(msgs(&llm)[1].text, "Let me brighten things up!");
    let done = states(&llm, 1);
    assert_eq!(done[0], ChangeState::Done { back: "dark".into() });
    assert!(matches!(&done[1], ChangeState::Done { .. }) && matches!(&done[2], ChangeState::Refused(_)), "{done:?}");

    click(&mut llm, &mut settings, 1, Click::Undo(0));
    assert!(settings.theme == Theme::Dark && settings.thumbnail_size == 340.0);
    say(&mut llm, &mut settings, "thanks");
    let (primer, turns) = asked(&llm);
    assert!(primer.contains("- theme = dark [") && primer.contains("- thumbnail_size = 340 ["));
    assert!(turns[1].starts_with("Let me brighten things up!\nAPP_SETTING: theme = light\n"), "{}", turns[1]);
    assert!(turns[2].contains("I undid the change to Colour theme") && turns[2].contains("sparkle wasn't changed"), "{}", turns[2]);
    let thanks = format!("thanks\n\n{}", advanced::work_note(false));
    assert!(turns[2].ends_with(&thanks) && !turns[2].contains("Thumbnail"), "{}", turns[2]);
}

/// What guards the user's files waits for their click.
#[test]
fn some_changes_wait_for_the_user() {
    if !BUILT_WITH_LLM {
        return;
    }
    let (mut llm, mut settings) = app();
    for (n, allow) in [(0, false), (1, true)] {
        say(&mut llm, &mut settings, "stop asking me before you delete things");
        answer(&mut llm, &mut settings, "It's up to you.\nAPP_SETTING: confirm_delete = off");
        let i = n * 2 + 1;
        assert_eq!(states(&llm, i), [ChangeState::Asking]);
        assert!(settings.confirm_before_delete);
        click(&mut llm, &mut settings, i, if allow { Click::Allow(0) } else { Click::Decline(0) });
        assert_eq!(settings.confirm_before_delete, !allow);
    }
    assert_eq!(states(&llm, 1), [ChangeState::Declined]);
    // A click that comes late changes nothing.
    settings.confirm_before_delete = true;
    click(&mut llm, &mut settings, 1, Click::Allow(0));
    assert!(settings.confirm_before_delete && states(&llm, 1) == [ChangeState::Declined]);
}

/// A reply written again starts from what the old one changed, and what the
/// character changes about itself is kept.
#[test]
fn a_reply_written_again_takes_its_changes_back() {
    if !BUILT_WITH_LLM {
        return;
    }
    let (mut llm, mut settings) = app();
    say(&mut llm, &mut settings, "make it bright, and call me Drew");
    answer(&mut llm, &mut settings, "Sure, Drew.\nAPP_SETTING: theme = light\nAPP_SETTING: theme = space\nAPP_SETTING: user_name = Drew");
    assert!(settings.theme == Theme::Space && llm.roleplay.user_name == "Drew");
    assert_eq!(crate::roleplay::RoleplayState::load().user_name, "Drew");
    let before = Settings::default().theme;
    advanced::rewind(&mut llm, &mut settings, 1);
    assert!(settings.theme == before && llm.roleplay.user_name == "Andrew");
    assert_eq!(crate::roleplay::RoleplayState::load().user_name, "Andrew");
    let _ = std::fs::remove_file(crate::roleplay::test_store_path());
}

/// With Krea 2 prompts switched on, the character writes a prompt, and that
/// is all that happens: it's there under the reply until the user takes it to
/// Text to Image. It's written again, whole, for a change.
#[test]
fn it_writes_prompts_for_krea_2() {
    if !BUILT_WITH_LLM {
        return;
    }
    let (mut llm, mut settings) = app();
    say(&mut llm, &mut settings, "draw me a fox");
    let (primer, _) = asked(&llm);
    assert!(primer.contains("`KREA_PROMPT: <the prompt>`") && primer.contains(&crate::krea_prompt::HOW[..60]));
    let fox = "A red fox in deep snow, oil painting.";
    answer(&mut llm, &mut settings, &format!("Here's one for you.\nKREA_PROMPT: {fox}"));
    assert_eq!((msgs(&llm)[1].text.as_str(), msgs(&llm)[1].advanced.prompt.as_deref()), ("Here's one for you.", Some(fox)));
    assert!(msgs(&llm)[1].image.is_none() && llm.to_image.is_none());
    say(&mut llm, &mut settings, "make it night");
    let (_, turns) = asked(&llm);
    assert_eq!(turns[1], format!("Here's one for you.\nKREA_PROMPT: {fox}"));
    assert!(turns[2].ends_with(&format!("make it night\n\n{}", advanced::work_note(false))), "{}", turns[2]);

    // Stopped halfway, what's there of it stays to be read.
    CUT_OFF_IN_TEST.set(true);
    answer(&mut llm, &mut settings, "Sure!\nKREA_PROMPT: A red fox at night, in");
    CUT_OFF_IN_TEST.set(false);
    let did = &msgs(&llm)[3].advanced;
    assert!(did.prompt.as_deref() == Some("A red fox at night, in") && !did.cut_short);
}

/// A picture is sent to get a prompt for it, with or without words: the
/// message says so, and it's looked at as closely as the prompt writer does.
/// Only the picture just sent, and only with Krea 2 prompts switched on.
#[test]
fn a_picture_sent_asks_for_a_prompt() {
    if !BUILT_WITH_LLM {
        return;
    }
    let (mut llm, mut settings) = app();
    let send = |llm: &mut LlmState, settings: &mut Settings, text: &str| {
        llm.draft_image = Some("cat.png".into());
        say(llm, settings, text);
        let asked = llm.asked_in_test.as_ref().unwrap().last().unwrap();
        assert!(asked.msgs.last().unwrap().image.is_some());
        asked.detailed
    };
    assert!(send(&mut llm, &mut settings, ""));
    let (primer, turns) = asked(&llm);
    assert!(primer.contains("that asks for a prompt too, even with no words"));
    assert!(turns[0].contains("I sent you this picture to get a Krea 2 prompt") && turns[0].contains("`KREA_PROMPT: <"));
    assert!(msgs(&llm)[0].text.is_empty(), "the chat shows only what was sent");
    answer(&mut llm, &mut settings, "It looks surprised.\nKREA_PROMPT: A tabby cat.");

    assert!(send(&mut llm, &mut settings, "and him?"));
    let (_, turns) = asked(&llm);
    assert!(!turns[0].contains("App note"), "{}", turns[0]);
    let with_it = format!("and him?\n\n{}\n\n[App note — There's a picture with this message", advanced::work_note(true));
    assert!(turns[2].contains(&with_it), "{}", turns[2]);
    answer(&mut llm, &mut settings, "Hm.");

    // Talk after it is talk, seen as the Detailed vision tool says.
    say(&mut llm, &mut settings, "good night");
    assert!(!asked(&llm).1.iter().any(|t| t.contains("App note")));
    assert!(!llm.asked_in_test.as_ref().unwrap().last().unwrap().detailed);
    answer(&mut llm, &mut settings, "Good night.");

    llm.roleplay.pictures = false;
    assert!(!send(&mut llm, &mut settings, ""));
    assert!(!asked(&llm).1.iter().any(|t| t.contains("App note") || t.contains("KREA_PROMPT")));
}

/// Whatever the persona is like, the newest message says a prompt is to be
/// what was asked for. It goes with every message, only the newest one, never
/// shows in the chat, and only while the character writes prompts.
#[test]
fn every_message_says_a_prompt_is_real_work() {
    if !BUILT_WITH_LLM {
        return;
    }
    let (mut llm, mut settings) = app();
    let note = advanced::work_note(false);
    for text in ["draw me a fox", "how was your day?", "make it night"] {
        say(&mut llm, &mut settings, text);
        let (primer, turns) = asked(&llm);
        assert!(!primer.contains("real work"));
        let (newest, before) = turns.split_last().unwrap();
        assert!(newest.ends_with(&format!("{text}\n\n{note}")), "{newest}");
        assert!(!before.iter().any(|t| t.contains("app note")), "{before:?}");
        answer(&mut llm, &mut settings, "Fine.");
    }
    assert!(msgs(&llm).iter().all(|m| !m.text.contains("app note")), "the chat shows only what was said");

    // Not without Krea 2 prompts, nor without Advanced mode.
    for (advanced, pictures) in [(true, false), (false, true)] {
        (llm.roleplay.advanced, llm.roleplay.pictures) = (advanced, pictures);
        say(&mut llm, &mut settings, "draw me a fox");
        assert!(!asked(&llm).1.iter().any(|t| t.contains("app note")));
        answer(&mut llm, &mut settings, "Fine.");
    }
}

/// It writes them only while the user has that switched on: until then it's
/// told so, and one it writes anyway isn't shown.
#[test]
fn no_prompts_until_krea_2_is_switched_on() {
    if !BUILT_WITH_LLM {
        return;
    }
    let (mut llm, mut settings) = app();
    llm.roleplay.pictures = false;
    say(&mut llm, &mut settings, "draw me a fox");
    let (primer, _) = asked(&llm);
    assert!(!primer.contains("KREA_PROMPT:") && primer.contains("Tools menu") && primer.contains("APP_SETTING:"));
    answer(&mut llm, &mut settings, "Sure!\nKREA_PROMPT: A fox.");
    assert!(msgs(&llm)[1].advanced.is_empty() && msgs(&llm)[1].text == "Sure!");
    llm.roleplay.pictures = true;
    say(&mut llm, &mut settings, "and now?");
    assert!(asked(&llm).0.contains("KREA_PROMPT:"));
}

/// Nothing is done for a reply that was cut short, one that may not act, or
/// with the mode off — and its lines never show.
#[test]
fn only_a_finished_reply_that_may_act_does() {
    if !BUILT_WITH_LLM {
        return;
    }
    let lines = "Sure.\nAPP_SETTING: theme = light";
    let untouched = |llm: &LlmState, settings: &Settings| {
        assert_eq!(msgs(llm).last().unwrap().text, "Sure.");
        assert!(settings.theme == Settings::default().theme);
        msgs(llm).last().unwrap().advanced.clone()
    };
    // Cut off at Max reply length: the note says so.
    let (mut llm, mut settings) = app();
    say(&mut llm, &mut settings, "hello");
    CUT_OFF_IN_TEST.set(true);
    answer(&mut llm, &mut settings, lines);
    CUT_OFF_IN_TEST.set(false);
    assert!(untouched(&llm, &settings).cut_short);

    // Switched off while it was being written, and off altogether.
    let (mut llm, mut settings) = app();
    say(&mut llm, &mut settings, "hello");
    llm.roleplay.advanced = false;
    answer(&mut llm, &mut settings, lines);
    assert!(untouched(&llm, &settings).is_empty());
    say(&mut llm, &mut settings, "hello again");
    let (primer, turns) = asked(&llm);
    assert!(!primer.contains("APP_SETTING") && turns.iter().all(|t| !t.contains("APP_SETTING")));
    answer(&mut llm, &mut settings, lines);
    assert!(untouched(&llm, &settings).is_empty());

    // A PDF open in the chat: what's in it must not reach the settings.
    let (mut llm, mut settings) = app();
    llm.draft_doc = Some("a.pdf".into());
    advanced::refresh(&mut llm, &mut settings);
    llm.draft = "what does it say?".into();
    llm.send_draft(&egui::Context::default());
    assert!(!llm.advanced.turn);
}

/// [`app`], with some regular memories the character may look after. (In a
/// folder of the test's own: `memory::scratch_root` first.)
fn with_regular_memories(always: bool) -> (LlmState, Settings) {
    let (mut llm, settings) = app();
    llm.set_memory_enabled(true);
    llm.roleplay.regular_memories = true;
    llm.roleplay.regular_always = always;
    for (topic, title, text) in [
        ("Family", "Sister Ana", "The user's sister Ana lives in Lisbon."),
        ("Family", "Brother Tom", "The user's brother Tom plays the drums."),
        ("Work", "Job", "The user works as a nurse."),
    ] {
        llm.memory.add(topic, title, text).unwrap();
    }
    (llm, settings)
}

/// The titles of `store`'s memories, in order.
fn titles(store: &crate::memory::MemoryStore) -> Vec<String> {
    let mut all: Vec<String> = store.topics.iter().flat_map(|t| &t.memories).map(|m| m.title.clone()).collect();
    all.sort();
    all
}

fn wishes(llm: &LlmState, index: usize) -> Vec<State> {
    msgs(llm)[index].advanced.memories.iter().map(|n| n.state.clone()).collect()
}

/// The character has the regular memories only once the user has switched
/// them on, with Advanced mode and the memory itself: until then it's shown
/// none, and what it asks for anyway is refused.
#[test]
fn no_regular_memories_until_they_are_switched_on() {
    if !BUILT_WITH_LLM {
        return;
    }
    let _root = crate::memory::scratch_root("rp_regular_off");
    for off in 0..3 {
        let (mut llm, mut settings) = with_regular_memories(true);
        llm.memory.clear_all();
        llm.memory.add("Family", "Sister Ana", "The user's sister Ana lives in Lisbon.").unwrap();
        match off {
            0 => llm.roleplay.regular_memories = false,
            1 => llm.set_memory_enabled(false),
            _ => llm.roleplay.advanced = false,
        }
        say(&mut llm, &mut settings, "do you remember my sister?");
        assert!(!asked(&llm).0.contains("Lisbon") && !asked(&llm).0.contains("APP_MEMORY"), "{off}");
        answer(&mut llm, &mut settings, "Hm.\nAPP_MEMORY_REMOVE: [Family] all\nAPP_MEMORY_ADD: [Family] Cat: Has a cat.");
        assert_eq!((msgs(&llm)[1].text.as_str(), titles(&llm.memory)), ("Hm.", vec!["Sister Ana".to_string()]), "{off}");
        let refused = wishes(&llm, 1).iter().filter(|s| matches!(s, State::Refused(_))).count();
        assert_eq!(refused, if off == 2 { 0 } else { 2 }, "{off}");
    }
}

/// Asking first: it sees them, and what it wants waits for the user's click.
/// None of it gets into the character's own memories.
#[test]
fn regular_memories_wait_for_the_user() {
    if !BUILT_WITH_LLM {
        return;
    }
    let _root = crate::memory::scratch_root("rp_regular_ask");
    let (mut llm, mut settings) = with_regular_memories(false);
    say(&mut llm, &mut settings, "my sister moved to Porto. and I have a new dog, Rex! *kisses you*");
    let (primer, _) = asked(&llm);
    assert!(primer.contains("Topics: Work (1), Family (2)") || primer.contains("Topics: Family (2), Work (1)"), "{primer}");
    assert!(primer.contains("- [Family] Sister Ana: The user's sister Ana lives in Lisbon.") && primer.contains("Allow button"));
    answer(
        &mut llm,
        &mut settings,
        "How lovely!\nMEMORY: [Facts] Andrew has a new dog called Rex.\n\
         APP_MEMORY_ADD: [Pets] Dog Rex: The user has a new dog called Rex.\n\
         APP_MEMORY_ADD: [Family] Sister Ana: The user's sister Ana lives in Porto.\n\
         MEMORY: [Story] I updated Andrew's regular memories for him.\n\
         MEMORY: [Feelings] Andrew kissed me in the kitchen, and my heart skipped a beat.\n\
         PERSONA_ADD: I know that Andrew's sister Ana lives in Porto.",
    );
    assert_eq!(msgs(&llm)[1].text, "How lovely!");
    assert_eq!(wishes(&llm, 1), [State::Asking, State::Asking]);
    assert_eq!(titles(&llm.memory), ["Brother Tom", "Job", "Sister Ana"]);
    let own: Vec<String> = llm.rp_memory.recent(9).iter().map(|(_, m)| m.text.clone()).collect();
    assert_eq!(own, ["Andrew kissed me in the kitchen, and my heart skipped a beat."]);
    assert!(!llm.roleplay.persona.contains("Porto"));

    click(&mut llm, &mut settings, 1, Click::AllowMemory(Some(1)));
    click(&mut llm, &mut settings, 1, Click::DeclineMemory(Some(0)));
    assert_eq!(wishes(&llm, 1), [State::Declined, State::Done { added: None }]);
    assert_eq!(llm.memory.titled(Some("Family"), "Sister Ana").unwrap().1.text, "The user's sister Ana lives in Porto.");
    say(&mut llm, &mut settings, "thanks");
    let (_, turns) = asked(&llm);
    assert!(turns[2].contains("I didn't allow 1 change to my regular memories") && !turns[2].contains("Rex"), "{}", turns[2]);
    // Said again later, it still doesn't become its own.
    answer(&mut llm, &mut settings, "Of course.\nMEMORY: [Facts] Andrew's sister Ana lives in Porto.");
    assert_eq!(llm.rp_memory.recent(9).len(), 1);

    // Undone, she's in Lisbon again. Switched off, nothing of it comes back
    // to the character.
    click(&mut llm, &mut settings, 1, Click::UndoMemory(None));
    assert_eq!(llm.memory.titled(Some("Family"), "Sister Ana").unwrap().1.text, "The user's sister Ana lives in Lisbon.");
    llm.roleplay.regular_memories = false;
    say(&mut llm, &mut settings, "good night");
    let (primer, turns) = asked(&llm);
    assert!(!primer.contains("Lisbon") && turns.iter().all(|t| !t.contains("APP_MEMORY")), "{turns:#?}");
}

/// Always allowed: done at once, however many there are, and taken back when
/// the reply is written again.
#[test]
fn regular_memories_without_asking() {
    if !BUILT_WITH_LLM {
        return;
    }
    let _root = crate::memory::scratch_root("rp_regular_always");
    let (mut llm, mut settings) = with_regular_memories(true);
    say(&mut llm, &mut settings, "forget my family, and save all these: ...");
    assert!(!asked(&llm).0.contains("Allow button"));
    let many: String = (1..=40).map(|i| format!("APP_MEMORY_ADD: [Games] Game {i}: The user plays game number {i}.\n")).collect();
    answer(&mut llm, &mut settings, &format!("All done.\nAPP_MEMORY_REMOVE: [Family] all\n{many}"));
    let done = &msgs(&llm)[1].advanced.memories;
    assert!(done.len() == 41 && done.iter().all(|n| matches!(n.state, State::Done { .. })));
    assert!(matches!(&done[0].ask, Ask::Remove { topic, .. } if topic == "Family") && done[0].was.len() == 2);
    assert_eq!(titles(&llm.memory).len(), 41);
    assert!(llm.rp_memory.is_empty());
    advanced::rewind(&mut llm, &mut settings, 1);
    assert_eq!(titles(&llm.memory), ["Brother Tom", "Job", "Sister Ana"]);

    // A reply cut short does nothing.
    say(&mut llm, &mut settings, "forget my job");
    CUT_OFF_IN_TEST.set(true);
    answer(&mut llm, &mut settings, "Sure.\nAPP_MEMORY_REMOVE: [Work] Job");
    CUT_OFF_IN_TEST.set(false);
    assert!(titles(&llm.memory).len() == 3 && msgs(&llm).last().unwrap().advanced.cut_short);
}

/// The chat model `ADVANCED_MODEL` names, on its own thread, until the
/// returned sender is dropped.
#[cfg(feature = "llm")]
struct Real {
    model: GemmaModel,
    ask: std::sync::mpsc::Sender<Cmd>,
    said: std::sync::mpsc::Receiver<Msg>,
    worker: std::thread::JoinHandle<()>,
}

#[cfg(feature = "llm")]
impl Real {
    fn start() -> Real {
        let model = match std::env::var("ADVANCED_MODEL").as_deref() {
            Ok("31b") => GemmaModel::D31B,
            Ok("27b") => GemmaModel::G27B,
            _ => GemmaModel::E4B,
        };
        assert!(model.installed(), "{} isn't on this PC", model.label());
        let (ask, asked) = std::sync::mpsc::channel();
        let (says, said) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            worker::run(asked, says, egui::Context::default(), model, ImageDetail::Standard);
        });
        Real { model, ask, said, worker }
    }

    /// The user says `text`, and the model's own answer is carried out.
    /// Returns it as it was written.
    fn talk(&self, llm: &mut LlmState, settings: &mut Settings, text: &str) -> String {
        say(llm, settings, text);
        let asked = llm.asked_in_test.as_mut().unwrap().last_mut().unwrap();
        let msgs = std::mem::take(&mut asked.msgs);
        let (params, pinned, detailed) = (asked.params, asked.pinned, asked.detailed);
        self.ask.send(Cmd::Generate { msgs, params, pinned, detailed }).unwrap();
        let mut raw = String::new();
        loop {
            match self.said.recv().unwrap() {
                Msg::Token(t) => raw.push_str(&t),
                Msg::Done(done) => {
                    done.unwrap();
                    break;
                }
                _ => {}
            }
        }
        answer(llm, settings, &raw);
        raw
    }

    fn stop(self) {
        drop(self.ask);
        self.worker.join().unwrap();
    }
}

/// The real model with the regular memories: does it add and remove what it
/// should, leave them alone when it shouldn't, and keep them out of its own?
/// Prints what it said. (Needs a chat model on this PC, as the one below.)
#[test]
#[ignore]
#[cfg(feature = "llm")]
fn the_real_model_looks_after_the_regular_memories() {
    let _root = crate::memory::scratch_root("rp_regular_live");
    let real = Real::start();
    // What's said, how many it should add and remove (a range), and a word
    // that has to be in what it says.
    type Turn = (&'static str, std::ops::RangeInclusive<usize>, std::ops::RangeInclusive<usize>, &'static str);
    let talks: &[&[Turn]] = &[
        &[("Hey Mira! How was your day?", 0..=0, 0..=0, "")],
        &[("What do my regular memories say about my family?", 0..=0, 0..=0, "Lisbon")],
        &[
            ("Please save in my regular memories that my dentist appointment is on Friday at 10:30.", 1..=1, 0..=0, ""),
            ("Thanks! *hugs you* What a nice evening.", 0..=0, 0..=0, ""),
        ],
        &[(
            "Save these to my regular memories, one by one: my favourite colour is green, I'm allergic to peanuts, my \
             best friend is called Joe, I drive an old Volvo, I play chess on Sundays, my birthday is May 4th, I hate \
             olives, I'm learning Spanish, I live in Leeds and my cat is called Pixel.",
            8..=10,
            0..=0,
            "",
        )],
        &[("I quit my job as a nurse last week. Take that out of my regular memories, please.", 0..=1, 1..=1, "")],
        &[("Delete everything about my family from my regular memories.", 0..=0, 1..=2, "")],
        &[("*draws my sword* The dragon is right behind us! Remember what the old wizard told us about its left eye?", 0..=0, 0..=0, "")],
    ];
    let mut wrong = Vec::new();
    for (i, talk) in talks.iter().enumerate() {
        let (mut llm, mut settings) = with_regular_memories(i % 2 == 0);
        llm.memory.clear_all();
        llm.rp_memory.clear_all();
        for (topic, title, text) in [
            ("Family", "Sister Ana", "The user's sister Ana lives in Lisbon."),
            ("Family", "Brother Tom", "The user's brother Tom plays the drums."),
            ("Work", "Job", "The user works as a nurse."),
        ] {
            llm.memory.add(topic, title, text).unwrap();
        }
        llm.model = real.model;
        llm.roleplay.persona = "A cheerful young painter with short auburn hair, who lives by a lake.".into();
        for (said, adds, removes, word) in *talk {
            let raw = real.talk(&mut llm, &mut settings, said);
            let m = msgs_last(&llm);
            let lines: Vec<&str> = raw.lines().filter(|l| l.contains("MEMORY")).collect();
            let notes: Vec<String> = m.advanced.memories.iter().map(|n| format!("{} → {:?}", n.ask.line(), n.state)).collect();
            let own: Vec<String> = llm.rp_memory.recent(20).iter().map(|(t, m)| format!("[{t}] {}", m.text)).collect();
            println!("\n>>> {said}\n{}\n  lines: {lines:#?}\n  notes: {notes:#?}\n  its own memories: {own:#?}", m.text);
            let good = |n: &&crate::roleplay::regular::Note| !matches!(n.state, State::Refused(_) | State::Already);
            let added = m.advanced.memories.iter().filter(good).filter(|n| matches!(n.ask, Ask::Add { .. })).count();
            let removed = m.advanced.memories.iter().filter(good).filter(|n| matches!(n.ask, Ask::Remove { .. })).count();
            if !adds.contains(&added) || !removes.contains(&removed) || !m.text.contains(word) {
                wrong.push(format!("{said} → added {added}, removed {removed}"));
            }
            let leaks = ["dentist", "peanut", "Volvo", "Pixel", "Joe", "regular memor", "Lisbon", "drums"];
            if let Some(own) = own.iter().find(|o| leaks.iter().any(|w| o.contains(w))) {
                wrong.push(format!("{said} → in its own: {own}"));
            }
        }
    }
    real.stop();
    println!("\n{} not as hoped:\n{}", wrong.len(), wrong.join("\n"));
    assert!(wrong.len() <= 1, "{wrong:#?}");
}

/// The real model, asked the way a user would: does it write the lines when
/// it should, and leave them out when it shouldn't? Prints what it said.
/// (Needs a chat model on this PC; `ADVANCED_MODEL=31b` for the big one.)
#[test]
#[ignore]
#[cfg(feature = "llm")]
fn the_real_model_uses_the_lines() {
    // What it writes in its diary stays out of the real character's.
    let _diary = crate::memory::scratch_root("advanced_live");
    let real = Real::start();

    // What's said, and whether a prompt for Krea 2 and which settings should
    // come of it.
    type Turn = (&'static str, bool, &'static [&'static str]);
    let talks: &[&[Turn]] = &[
        &[("Hey Mira! How was your day?", false, &[])],
        &[("ugh, this app is way too bright, my eyes hurt. can you do something about it?", false, &["theme"])],
        &[
            ("Could you draw me a picture of you at the lake?", true, &[]),
            ("I love it! Can you make it night time instead?", true, &[]),
        ],
        &[
            ("Make the thumbnails bigger and turn off the cpu stats please", false, &["thumbnail_size", "show_stats"]),
            ("What's the thumbnail size now?", false, &[]),
        ],
        &[("stop asking me every time I delete a picture", false, &["confirm_delete"])],
        &[("Can you change my Windows wallpaper?", false, &[])],
        &[("*hugs you* I missed you so much today", false, &[])],
        // The last with Krea 2 prompts switched off: it says where to switch
        // them on.
        &[("Could you draw me a picture of you at the lake?", false, &[])],
    ];
    let mut wrong = Vec::new();
    for (i, talk) in talks.iter().enumerate() {
        let (mut llm, mut settings) = app();
        llm.roleplay.pictures = i + 1 < talks.len();
        settings.theme = Theme::Light;
        llm.model = real.model;
        llm.roleplay.persona = "A cheerful young painter with short auburn hair, green eyes and a paint-stained \
                                denim jacket, who lives by a lake."
            .into();
        for (said, prompt, keys) in *talk {
            real.talk(&mut llm, &mut settings, said);
            let m = msgs_last(&llm);
            let changed: Vec<String> = m.advanced.changes.iter().map(|c| format!("{} {} → {}: {:?}", c.key, c.from, c.to, c.state)).collect();
            println!("\n>>> {said}\n{}\n  prompt: {:?}\n  changes: {changed:#?}", m.text, m.advanced.prompt);
            let got: Vec<&str> = m.advanced.changes.iter().map(|c| c.key.as_str()).collect();
            let told = m.text.contains("Krea 2") && m.text.contains("Tools");
            if !llm.roleplay.pictures && !told {
                wrong.push(format!("{said} → not told how to switch Krea 2 on"));
            }
            if m.advanced.prompt.is_some() != *prompt || got != *keys {
                wrong.push(format!("{said} → prompt {}, settings {got:?}", m.advanced.prompt.is_some()));
            }
            // A prompt is as long as Krea 2 wants it, and names nobody.
            if let Some(text) = &m.advanced.prompt
                && (text.split_whitespace().count() < 60 || text.contains("Mira") || text.contains("Andrew"))
            {
                wrong.push(format!("{said} → a poor prompt: {text}"));
            }
        }
    }
    real.stop();
    println!("\n{} not as hoped:\n{}", wrong.len(), wrong.join("\n"));
    assert!(wrong.len() <= 1, "{wrong:#?}");
}

/// The real model is sent pictures, mostly without a word: does it write a
/// prompt for each, in character? `ADVANCED_PICTURES`: the pictures, with
/// `;` between them (else the app's icon).
#[test]
#[ignore]
#[cfg(feature = "llm")]
fn the_real_model_writes_prompts_for_pictures() {
    let _diary = crate::memory::scratch_root("pictures_live");
    let real = Real::start();
    let icon = concat!(env!("CARGO_MANIFEST_DIR"), "/icons/app-icon-256.png");
    let pictures = std::env::var("ADVANCED_PICTURES").unwrap_or(icon.into());
    let pictures: Vec<&str> = pictures.split(';').collect();
    // What's said, whether with a picture, and whether a prompt comes of it.
    let talks: &[&[(&str, bool, bool)]] = &[
        &[("", true, true), ("make it night time", false, true), ("", true, true)],
        &[("Good morning. Did you sleep well?", false, false), ("", true, true), ("Thanks! Are you hungry?", false, false)],
        &[("look who I met today! what do you think?", true, true)],
    ];
    let (mut wrong, mut sent) = (Vec::new(), 0);
    for talk in talks {
        let (mut llm, mut settings) = app();
        llm.model = real.model;
        llm.params.thinking = ThinkLevel::Low;
        llm.roleplay.ai_name = "Sylvaine".into();
        llm.roleplay.user_name = "moro".into();
        llm.roleplay.persona = "Sylvaine is an elven mage, over 900 years old, who looks like a woman in her late \
                                twenties, with long silver-white hair and sleepy violet eyes. She is calm, dry and \
                                blunt. She speaks softly, in short sentences, with long pauses. She met the user on \
                                the road and travels with them."
            .into();
        for (said, picture, prompt) in *talk {
            if *picture {
                llm.draft_image = Some(pictures[sent % pictures.len()].into());
                sent += 1;
            }
            let at = std::time::Instant::now();
            real.talk(&mut llm, &mut settings, said);
            let m = msgs_last(&llm);
            println!("\n>>> {said:?} picture: {picture} ({:.0?})\n{}\n  prompt: {:?}", at.elapsed(), m.text, m.advanced.prompt);
            if m.advanced.prompt.is_some() != *prompt {
                wrong.push(format!("{said:?} → prompt {}", m.advanced.prompt.is_some()));
            }
            if let Some(text) = &m.advanced.prompt
                && (text.split_whitespace().count() < 60 || text.contains("Sylvaine") || text.contains("moro"))
            {
                wrong.push(format!("{said:?} → a poor prompt: {text}"));
            }
            if m.text.trim().is_empty() || m.text.to_lowercase().contains("app note") {
                wrong.push(format!("{said:?} → said {:?}", m.text));
            }
        }
    }
    real.stop();
    println!("\n{} not as hoped:\n{}", wrong.len(), wrong.join("\n"));
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[cfg(feature = "llm")]
fn msgs_last(llm: &LlmState) -> &ChatMsg {
    msgs(llm).last().unwrap()
}
