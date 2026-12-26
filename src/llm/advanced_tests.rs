//! Role play's Advanced mode, end to end but for the model: a test answers
//! in its place, and looks at what it was asked, what became of what it
//! wrote, and what the app was left like.

use super::*;
use crate::roleplay::advanced::{self, ChangeState, Click, PictureState, Shape};
use crate::roleplay::app_settings::PictureSettings;
use crate::settings::Settings;
use crate::theme::Theme;

/// A chat with a character in Advanced mode, and Krea 2 switched on for it.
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
    assert!(primer.contains("[Role play]") && primer.contains("- theme = dark [") && primer.contains("MAKE_IMAGE:"));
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
    assert!(turns[2].ends_with("thanks") && !turns[2].contains("Thumbnail"), "{}", turns[2]);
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

/// A picture is queued for main.rs, found again by its number, and shown
/// with the reply that asked for it.
#[test]
fn a_picture_comes_into_its_reply() {
    if !BUILT_WITH_LLM {
        return;
    }
    let (mut llm, mut settings) = app();
    say(&mut llm, &mut settings, "draw me a fox");
    answer(&mut llm, &mut settings, "One moment…\nMAKE_IMAGE: [portrait] A red fox in deep snow, oil painting.");
    assert!(llm.advanced.picture_waits());
    let id = llm.advanced.next_picture().unwrap();
    assert_eq!(advanced::picture_of(&llm, id), Some((Shape::Portrait, "A red fox in deep snow, oil painting.".into())));
    // Not done by the next message: the character is told so.
    say(&mut llm, &mut settings, "is it done?");
    let (_, turns) = asked(&llm);
    assert_eq!(turns[1], "One moment…\nMAKE_IMAGE: [portrait] A red fox in deep snow, oil painting.");
    assert!(turns[2].contains("isn't done yet"));
    answer(&mut llm, &mut settings, "Nearly!");
    advanced::set_picture(&mut llm, id, PictureState::Ready("fox.png".into()));
    assert_eq!(msgs(&llm)[1].image.as_deref(), Some(std::path::Path::new("fox.png")));
    assert!(msgs(&llm)[3].image.is_none() && msgs(&llm)[3].advanced.is_empty());

    // One that failed can be asked for again; one that's waiting, stopped.
    advanced::set_picture(&mut llm, id, PictureState::Failed("no room".into()));
    click(&mut llm, &mut settings, 1, Click::PictureAgain);
    let state = |llm: &LlmState| msgs(llm)[1].advanced.picture.clone().unwrap();
    assert!(state(&llm).state == PictureState::Waiting && state(&llm).id != id && !advanced::wanted(&llm, id));
    click(&mut llm, &mut settings, 1, Click::StopPicture);
    assert!(state(&llm).state == PictureState::Stopped && !llm.advanced.picture_waits());

    // With Krea 2 not there, the reply says why, and nothing waits.
    llm.advanced.no_pictures = Some("Krea 2 isn't downloaded yet.".into());
    say(&mut llm, &mut settings, "another one");
    assert!(!asked(&llm).0.contains("MAKE_IMAGE:"));
    answer(&mut llm, &mut settings, "MAKE_IMAGE: A fox.");
    assert!(!llm.advanced.picture_waits());
    let last = msgs(&llm).last().unwrap();
    assert!(matches!(&last.advanced.picture.as_ref().unwrap().state, PictureState::Failed(why) if why.contains("downloaded")));
}

/// Krea 2 is the character's only while the user has it switched on: until
/// then it's told so, and a picture it asks for anyway isn't made.
#[test]
fn no_pictures_until_krea_2_is_switched_on() {
    if !BUILT_WITH_LLM {
        return;
    }
    let (mut llm, mut settings) = app();
    llm.roleplay.pictures = false;
    say(&mut llm, &mut settings, "draw me a fox");
    let (primer, _) = asked(&llm);
    assert!(!primer.contains("MAKE_IMAGE:") && primer.contains("switched off for you") && primer.contains("APP_SETTING:"));
    answer(&mut llm, &mut settings, "Sure!\nMAKE_IMAGE: A fox.");
    let state = |llm: &LlmState| msgs(llm)[1].advanced.picture.clone().unwrap().state;
    let off = PictureState::Failed(advanced::PICTURES_OFF.into());
    assert!(state(&llm) == off && !llm.advanced.picture_waits());
    // Trying again does nothing more until it's on.
    click(&mut llm, &mut settings, 1, Click::PictureAgain);
    assert!(state(&llm) == off && !llm.advanced.picture_waits());
    llm.roleplay.pictures = true;
    click(&mut llm, &mut settings, 1, Click::PictureAgain);
    assert!(state(&llm) == PictureState::Waiting && llm.advanced.picture_waits());
    say(&mut llm, &mut settings, "and a dog?");
    assert!(asked(&llm).0.contains("MAKE_IMAGE:"));
}

/// Nothing is done for a reply that was cut short, one that may not act, or
/// with the mode off — and its lines never show.
#[test]
fn only_a_finished_reply_that_may_act_does() {
    if !BUILT_WITH_LLM {
        return;
    }
    let lines = "Sure.\nMAKE_IMAGE: A fox.\nAPP_SETTING: theme = light";
    let untouched = |llm: &LlmState, settings: &Settings| {
        assert_eq!(msgs(llm).last().unwrap().text, "Sure.");
        assert!(settings.theme == Settings::default().theme && !llm.advanced.picture_waits());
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

/// The real model, asked the way a user would: does it write the lines when
/// it should, and leave them out when it shouldn't? Prints what it said.
/// (Needs a chat model on this PC; `ADVANCED_MODEL=31b` for the big one.)
#[test]
#[ignore]
#[cfg(feature = "llm")]
fn the_real_model_uses_the_lines() {
    let model = match std::env::var("ADVANCED_MODEL").as_deref() {
        Ok("31b") => GemmaModel::D31B,
        Ok("27b") => GemmaModel::G27B,
        _ => GemmaModel::E4B,
    };
    assert!(model.installed(), "{} isn't on this PC", model.label());
    // What it writes in its diary stays out of the real character's.
    let _diary = crate::memory::scratch_root("advanced_live");
    let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
    let (msg_tx, msg_rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        worker::run(cmd_rx, msg_tx, egui::Context::default(), model, ImageDetail::Standard);
    });

    // What's said, and whether a picture and which settings should come of it.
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
        // The last with Krea 2 switched off for the character: it says where
        // to switch it on.
        &[("Could you draw me a picture of you at the lake?", false, &[])],
    ];
    let mut wrong = Vec::new();
    for (i, talk) in talks.iter().enumerate() {
        let (mut llm, mut settings) = app();
        llm.roleplay.pictures = i + 1 < talks.len();
        settings.theme = Theme::Light;
        llm.model = model;
        llm.roleplay.persona = "A cheerful young painter with short auburn hair, green eyes and a paint-stained \
                                denim jacket, who lives by a lake."
            .into();
        for (said, picture, keys) in *talk {
            say(&mut llm, &mut settings, said);
            let asked = llm.asked_in_test.as_mut().unwrap().last_mut().unwrap();
            let msgs = std::mem::take(&mut asked.msgs);
            let (params, pinned) = (asked.params, asked.pinned);
            cmd_tx.send(Cmd::Generate { msgs, params, pinned, detailed: false }).unwrap();
            let mut raw = String::new();
            loop {
                match msg_rx.recv().unwrap() {
                    Msg::Token(t) => raw.push_str(&t),
                    Msg::Done(done) => {
                        done.unwrap();
                        break;
                    }
                    _ => {}
                }
            }
            answer(&mut llm, &mut settings, &raw);
            let m = msgs_last(&llm);
            let changed: Vec<String> = m.advanced.changes.iter().map(|c| format!("{} {} → {}: {:?}", c.key, c.from, c.to, c.state)).collect();
            println!("\n>>> {said}\n{}\n  picture: {:?}\n  changes: {changed:#?}", m.text, m.advanced.picture);
            let got: Vec<&str> = m.advanced.changes.iter().map(|c| c.key.as_str()).collect();
            let told = m.text.contains("Krea 2") && m.text.contains("Tools");
            if !llm.roleplay.pictures && !told {
                wrong.push(format!("{said} → not told how to switch Krea 2 on"));
            }
            if m.advanced.picture.is_some() != *picture || got != *keys {
                wrong.push(format!("{said} → picture {}, settings {got:?}", m.advanced.picture.is_some()));
            }
            if let Some(id) = m.advanced.picture.as_ref().map(|p| p.id) {
                advanced::set_picture(&mut llm, id, PictureState::Ready("done.png".into()));
            }
        }
    }
    drop(cmd_tx);
    worker.join().unwrap();
    println!("\n{} not as hoped:\n{}", wrong.len(), wrong.join("\n"));
    assert!(wrong.len() <= 1, "{wrong:#?}");
}

#[cfg(feature = "llm")]
fn msgs_last(llm: &LlmState) -> &ChatMsg {
    msgs(llm).last().unwrap()
}
