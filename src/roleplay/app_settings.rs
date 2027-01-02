//! The app's settings as Advanced mode has them (src/roleplay/advanced.rs):
//! one list of what the character is shown and may change, each under a key
//! it names in an `APP_SETTING: key = value` line.
//!
//! Every value goes through text both ways: [`Entry::get`] writes it the way
//! the list shows it, and [`Entry::set`] reads exactly that back — so a
//! change can be undone by setting the text it had before. What the model
//! writes is read generously ([`read`]: "yes", "400px", "liquid glass", "a
//! light blue") and only ever ends up as a value the setting's own control
//! could have been given.
//!
//! Not everything is the character's to change ([`Rule`]): what guards the
//! user's files, what leaves this PC and what it remembers wait for the
//! user's click, and what this PC shares with others can only be looked at.
//! Passwords, keys, addresses and folder paths aren't in the list at all.
//!
//! A setting that is added to the app and forgotten here fails a test
//! (`every_setting_is_listed_or_left_out_on_purpose`).

use super::RoleplayState;
use crate::llm::{GemmaModel, ImageDetail, ThinkLevel};
use crate::settings::{Layout, Settings, UI_SCALE_STEPS};
use crate::theme::{Backdrop, Theme};
use crate::train::krea2::{Optimizer, TrainPreset};

/// The Krea 2 view's own settings (`GenerateState::picture_settings`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PictureSettings {
    /// The edge a square picture has; the other shapes scale with it.
    pub size: i32,
    pub steps: i32,
}

/// What the settings live in.
pub struct App<'a> {
    pub settings: &'a mut Settings,
    pub rp: &'a mut RoleplayState,
    /// `None` where nothing generates (the macOS build).
    pub picture: Option<&'a mut PictureSettings>,
}

/// The settings that are only there where something generates.
const KREA_2: &str = "Text to Image with Krea 2";

/// What the character may do with a setting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    /// Change it when the user asks (with Undo under the reply).
    Free,
    /// Ask for it: the user's click under the reply makes the change.
    Ask,
    /// The same, but only for switching it off.
    AskOff,
    /// Only look: the user changes it in Settings.
    Look,
}

/// The values a setting takes.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Switch,
    /// Lowest, highest, and the step it moves in.
    Number(f64, f64, f64),
    Choice(&'static [&'static str]),
    /// One of the chat models downloaded to this PC.
    Model,
    /// `#rrggbb`; with `true`, "auto" too (the theme's own colour).
    Colour(bool),
    /// The interface size: "auto", or one of the steps in percent.
    Scale,
    /// Words, up to this many characters.
    Words(usize),
    /// Nothing to set: how things stand.
    Fact,
}

/// One setting.
pub struct Entry {
    group: &'static str,
    pub key: &'static str,
    /// Its name in the app's own Settings, for the note under the reply.
    pub label: &'static str,
    kind: Kind,
    pub rule: Rule,
    /// What it does, for the character: a few words.
    about: &'static str,
    get: fn(&App) -> String,
    set: fn(&mut App, &str),
}

fn on_off(on: bool) -> String {
    if on { "on" } else { "off" }.to_string()
}

fn number(v: f64, step: f64) -> String {
    let decimals = if step >= 1.0 { 0 } else { (-step.log10()).ceil() as usize };
    format!("{v:.decimals$}")
}

fn hex(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

/// `#rrggbb` as [`hex`] writes it.
fn rgb(text: &str) -> Option<[u8; 3]> {
    let digits = text.strip_prefix('#').unwrap_or(text);
    if digits.len() != 6 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let part = |i: usize| u8::from_str_radix(&digits[i..i + 2], 16).ok();
    Some([part(0)?, part(2)?, part(4)?])
}

fn override_text(on: bool, c: [u8; 3]) -> String {
    if on { hex(c) } else { "auto".to_string() }
}

fn set_override(on: &mut bool, c: &mut [u8; 3], text: &str) {
    match rgb(text) {
        Some(new) => (*on, *c) = (true, new),
        None => *on = false,
    }
}

/// A number a setting's `set` was given ([`read`] has checked it).
fn num(text: &str) -> f64 {
    text.parse().unwrap_or_default()
}

/// Where in `names` the value `text` is (a choice's `set`, after [`read`]).
fn at(names: &[&str], text: &str) -> usize {
    names.iter().position(|n| *n == text).unwrap_or(0)
}

const ROLE_PLAY: &str = "Role play";

const THEMES: [&str; 6] = ["dark", "light", "space", "aurora", "glass", "liquid glass"];
const THEME_OF: [Theme; 6] =
    [Theme::Dark, Theme::Light, Theme::Space, Theme::Aurora, Theme::Glass, Theme::LiquidGlass];
const BACKDROPS: [&str; 5] = ["solid", "starfield", "aurora", "black hole", "flowing colours"];
const BACKDROP_OF: [Backdrop; 5] =
    [Backdrop::Solid, Backdrop::Starfield, Backdrop::Aurora, Backdrop::BlackHole, Backdrop::Flow];
const SIMILAR: [&str; 3] = ["clip", "dinov2", "both"];
const LAYOUTS: [&str; 2] = ["panels", "gallery"];
const PANES: [&str; 2] = ["dark", "light"];
const THINKING: [&str; 5] = ["off", "low", "medium", "high", "max"];
const DETAILS: [&str; 3] = ["standard", "high", "maximum"];
const PRESETS: [&str; 4] = ["character", "style", "object", "max detail"];
const PRESET_OF: [TrainPreset; 4] =
    [TrainPreset::Character, TrainPreset::Style, TrainPreset::Object, TrainPreset::MaxDetail];
const OPTIMIZERS: [&str; 4] = ["auto", "adamw", "adamw 8-bit", "adafactor"];
const OPTIMIZER_OF: [Optimizer; 4] =
    [Optimizer::Auto, Optimizer::AdamW, Optimizer::AdamW8bit, Optimizer::Adafactor];
const RESOLUTIONS: [&str; 2] = ["768", "1024"];

fn name_of<T: PartialEq>(value: &T, of: &[T], names: &[&str]) -> String {
    of.iter().position(|v| v == value).and_then(|i| names.get(i)).copied().unwrap_or("?").to_string()
}

/// A switch in `App`: its place in the list, and the field it is.
macro_rules! switch {
    ($group:literal, $key:literal, $label:literal, $rule:ident, $about:literal, $a:ident => $field:expr) => {
        Entry {
            group: $group,
            key: $key,
            label: $label,
            kind: Kind::Switch,
            rule: Rule::$rule,
            about: $about,
            get: |$a| on_off($field),
            set: |$a, v| $field = v == "on",
        }
    };
}

/// A number in `App`, on its control's range and step.
macro_rules! number {
    ($group:literal, $key:literal, $label:literal, $lo:literal..=$hi:literal / $step:literal, $about:literal,
     $a:ident => $field:expr, $t:ty) => {
        Entry {
            group: $group,
            key: $key,
            label: $label,
            kind: Kind::Number($lo, $hi, $step),
            rule: Rule::Free,
            about: $about,
            get: |$a| number($field as f64, $step),
            set: |$a, v| $field = num(v) as $t,
        }
    };
}

/// The longest a setting made of words may be.
const MAX_WORDS: usize = 400;

/// Something to look at only.
macro_rules! fact {
    ($group:literal, $key:literal, $label:literal, $about:literal, $a:ident => $get:expr) => {
        Entry {
            group: $group,
            key: $key,
            label: $label,
            kind: Kind::Fact,
            rule: Rule::Look,
            about: $about,
            get: |$a| $get,
            set: |_, _| {},
        }
    };
}

/// The settings, in the order the character is shown them.
#[rustfmt::skip]
static ENTRIES: &[Entry] = &[
    // --- Settings → General ---
    switch!("General", "show_stats", "Show CPU / RAM stats", Free, "meters in the top bar", a => a.settings.show_stats),
    switch!("General", "movable_popups", "Movable popups", Free, "popups can be dragged and stay where left", a => a.settings.movable_popups),
    number!("General", "prefetch_radius", "Prefetch radius", 0.0..=3.0 / 1.0, "images loaded ahead; more is smoother, uses memory", a => a.settings.prefetch_radius, usize),
    number!("General", "thumbnail_size", "Thumbnail size", 120.0..=400.0 / 10.0, "pixels", a => a.settings.thumbnail_size, f32),
    switch!("General", "hd_thumbnails", "HD thumbnails", Free, "sharper, uses more memory", a => a.settings.hd_thumbnails),
    switch!("General", "unload_thumbnails", "Unload off-screen thumbnails", Free, "saves memory; off scrolls back smoother", a => a.settings.unload_offscreen_thumbs),
    switch!("General", "loop_videos", "Loop videos", Free, "", a => a.settings.loop_video),
    switch!("General", "video_previews", "Video thumbnail previews", Free, "video tiles play; uses more CPU", a => a.settings.video_thumbnail_play),
    switch!("General", "confirm_delete", "Confirm before deleting", AskOff, "asks before an image is deleted", a => a.settings.confirm_before_delete),
    switch!("General", "live_file_updates", "Live file updates", Free, "new files in the open folder show up by themselves", a => a.settings.live_file_updates),
    switch!("General", "advanced_tools", "Advanced settings", Free, "Find Issues can turn videos into images; the viewer and gallery get a button to find similar images; pictures in Text to Image get one that shows how they were made", a => a.settings.advanced_tools),
    Entry {
        group: "General", key: "similar_model", label: "Model for similar images", kind: Kind::Choice(&SIMILAR), rule: Rule::Free, about: "clip goes by what's in a picture, dinov2 by its looks, both is a little better but slower; for the advanced settings",
        get: |a| name_of(&a.settings.similar_model, &crate::similar::Pick::ALL, &SIMILAR),
        set: |a, v| a.settings.similar_model = crate::similar::Pick::ALL[at(&SIMILAR, v)],
    },
    #[cfg(feature = "avif")]
    switch!("General", "extended_formats", "Extended formats", Free, "opens AVIF, HEIC and camera RAW", a => a.settings.enable_extended_formats),
    fact!("General", "folders", "Folders", "", a => format!(
        "input folder {}, output folder {}",
        if a.settings.input_folder.trim().is_empty() { "not set" } else { "set" },
        if a.settings.output_folder.trim().is_empty() { "not set" } else { "set" },
    )),
    // --- Settings → Appearance ---
    Entry {
        group: "Appearance", key: "layout", label: "Layout", kind: Kind::Choice(&LAYOUTS), rule: Rule::Free, about: "",
        get: |a| name_of(&a.settings.layout, &[Layout::Panels, Layout::Gallery], &LAYOUTS),
        set: |a, v| a.settings.layout = [Layout::Panels, Layout::Gallery][at(&LAYOUTS, v)],
    },
    Entry {
        group: "Appearance", key: "interface_size", label: "Interface size", kind: Kind::Scale, rule: Rule::Free, about: "text, icons and panels",
        get: |a| if a.settings.ui_scale_auto { "auto".into() } else { format!("{}%", (a.settings.ui_scale * 100.0).round()) },
        set: |a, v| match v.trim_end_matches('%').parse::<f32>() {
            Ok(percent) => (a.settings.ui_scale_auto, a.settings.ui_scale) = (false, percent / 100.0),
            Err(_) => a.settings.ui_scale_auto = true,
        },
    },
    Entry {
        group: "Appearance", key: "theme", label: "Colour theme", kind: Kind::Choice(&THEMES), rule: Rule::Free, about: "",
        get: |a| name_of(&a.settings.theme, &THEME_OF, &THEMES),
        set: |a, v| a.settings.theme = THEME_OF[at(&THEMES, v)],
    },
    Entry {
        group: "Appearance", key: "glass_panels", label: "Glass panels", kind: Kind::Choice(&PANES), rule: Rule::Free, about: "both glass themes",
        get: |a| PANES[usize::from(a.settings.glass_light)].into(),
        set: |a, v| a.settings.glass_light = v == "light",
    },
    Entry {
        group: "Appearance", key: "glass_background", label: "Glass background colour", kind: Kind::Colour(false), rule: Rule::Free, about: "both glass themes",
        get: |a| hex(a.settings.glass_bg),
        set: |a, v| if let Some(c) = rgb(v) { a.settings.glass_bg = c },
    },
    Entry {
        // (Not flowing colours: see `Settings::liquid_backdrop`.)
        group: "Appearance", key: "glass_backdrop", label: "Glass backdrop", kind: Kind::Choice(BACKDROPS.split_at(4).0), rule: Rule::Free, about: "theme glass only",
        get: |a| name_of(&a.settings.glass_backdrop, &BACKDROP_OF, &BACKDROPS),
        set: |a, v| a.settings.glass_backdrop = BACKDROP_OF[at(&BACKDROPS, v)],
    },
    Entry {
        group: "Appearance", key: "liquid_glass_backdrop", label: "Liquid Glass backdrop", kind: Kind::Choice(&BACKDROPS), rule: Rule::Free, about: "theme liquid glass only",
        get: |a| name_of(&a.settings.liquid_backdrop, &BACKDROP_OF, &BACKDROPS),
        set: |a, v| a.settings.liquid_backdrop = BACKDROP_OF[at(&BACKDROPS, v)],
    },
    Entry {
        group: "Appearance", key: "chat_text_colour", label: "Chat text colour", kind: Kind::Colour(true), rule: Rule::Free, about: "",
        get: |a| override_text(a.settings.ai_chat_text_enabled, a.settings.ai_chat_text),
        set: |a, v| set_override(&mut a.settings.ai_chat_text_enabled, &mut a.settings.ai_chat_text, v),
    },
    Entry {
        group: "Appearance", key: "chat_icon_colour", label: "Chat icon colour", kind: Kind::Colour(true), rule: Rule::Free, about: "",
        get: |a| override_text(a.settings.ai_chat_icon_enabled, a.settings.ai_chat_icon),
        set: |a, v| set_override(&mut a.settings.ai_chat_icon_enabled, &mut a.settings.ai_chat_icon, v),
    },
    Entry {
        group: "Appearance", key: "orb_colour", label: "Orb colour", kind: Kind::Colour(true), rule: Rule::Free, about: "the glowing AI orb",
        get: |a| override_text(a.settings.ai_orb_color_enabled, a.settings.ai_orb_color),
        set: |a, v| set_override(&mut a.settings.ai_orb_color_enabled, &mut a.settings.ai_orb_color, v),
    },
    // --- Settings → AI Model, and AI Settings ---
    Entry {
        group: "AI", key: "chat_model", label: "Chat model", kind: Kind::Model, rule: Rule::Free, about: "what you run on; loads with the next message",
        get: |a| a.settings.ai_gemma_model.label().into(),
        set: |a, v| if let Some(m) = GemmaModel::ALL.into_iter().find(|m| m.label() == v) { a.settings.ai_gemma_model = m },
    },
    Entry {
        group: "AI", key: "thinking", label: "Thinking", kind: Kind::Choice(&THINKING), rule: Rule::Free, about: "less answers sooner; thinking models only",
        get: |a| THINKING[a.settings.ai_gen.thinking.index()].into(),
        set: |a, v| a.settings.ai_gen.thinking = ThinkLevel::ALL[at(&THINKING, v)],
    },
    number!("AI", "temperature", "Temperature", 0.0..=2.0 / 0.01, "higher is more surprising", a => a.settings.ai_gen.temperature, f32),
    number!("AI", "top_k", "Top K", 1.0..=128.0 / 1.0, "", a => a.settings.ai_gen.top_k, i32),
    number!("AI", "top_p", "Top P", 0.05..=1.0 / 0.01, "", a => a.settings.ai_gen.top_p, f32),
    number!("AI", "max_reply_length", "Max reply length", 256.0..=8192.0 / 64.0, "tokens", a => a.settings.ai_gen.max_tokens, usize),
    Entry {
        group: "AI", key: "image_detail", label: "Image detail", kind: Kind::Choice(&DETAILS), rule: Rule::Free, about: "how closely pictures are read; Gemma 4 only",
        get: |a| name_of(&a.settings.ai_image_detail, &ImageDetail::ALL, &DETAILS),
        set: |a, v| a.settings.ai_image_detail = ImageDetail::ALL[at(&DETAILS, v)],
    },
    switch!("AI", "detailed_vision", "Detailed vision", Free, "pictures read in close-ups too; slower", a => a.settings.ai_detailed_vision),
    switch!("AI", "read_aloud", "Read replies aloud", Free, "", a => a.settings.ai_auto_speak),
    Entry {
        group: "AI", key: "voice", label: "Voice", kind: Kind::Words(160), rule: Rule::Free, about: "gender, age, pitch, accent, in a few words",
        get: |a| a.settings.ai_voice_style.clone(),
        set: |a, v| a.settings.ai_voice_style = v.into(),
    },
    switch!("AI", "work_assistant", "Work assistant", Free, "you in the top bar, outside the chat", a => a.settings.ai_assistant),
    switch!("AI", "take_turns", "Take turns on the graphics card", Free, "off only if chat and image model both fit", a => a.settings.ai_assistant_swap),
    switch!("AI", "memory", "Remember across chats", Ask, "memory of ordinary chats, not your diary", a => a.settings.ai_memory_enabled),
    switch!("AI", "web_research", "Web research", Ask, "looks messages up online; Advanced mode rests while on", a => a.settings.ai_web_research),
    // --- Role play ---
    Entry {
        group: "Role play", key: "your_name", label: "AI's name", kind: Kind::Words(60), rule: Rule::Free, about: "",
        get: |a| a.rp.ai_name.clone(),
        set: |a, v| a.rp.ai_name = v.into(),
    },
    Entry {
        group: "Role play", key: "user_name", label: "Your name", kind: Kind::Words(60), rule: Rule::Free, about: "what you call the user",
        get: |a| a.rp.user_name.clone(),
        set: |a, v| a.rp.user_name = v.into(),
    },
    switch!("Role play", "date_and_time", "Date and time", Free, "you know the real date and time", a => a.rp.real_time),
    switch!("Role play", "thoughts_in_character", "Thoughts in character", Free, "", a => a.rp.thoughts_in_character),
    switch!("Role play", "own_goals", "Goals of its own", Free, "", a => a.rp.own_goals),
    switch!("Role play", "grows_on_its_own", "Grows on its own", Free, "your traits and persona change with the story", a => a.rp.own_growth),
    fact!("Role play", "advanced_mode", "Advanced mode", "what lets you do this; AI Settings → Role play", a => on_off(a.rp.advanced)),
    fact!("Role play", "regular_memories", "Regular memories", "whether you may use what the ordinary AI remembers; AI Settings → Role play", a => match (a.rp.regular_memories, a.rp.regular_always) {
        (false, _) => "off".to_string(),
        (true, false) => "on, asks first".to_string(),
        (true, true) => "on, always allowed".to_string(),
    }),
    fact!("Role play", "krea_prompts", "Krea 2 prompts", "whether you may write them; the switch is in the chat's Tools menu", a => on_off(a.rp.pictures)),
    // --- Text to Image, on Krea 2 ---
    Entry {
        group: KREA_2, key: "picture_size", label: "Krea 2 picture size", kind: Kind::Number(512.0, 2048.0, 64.0), rule: Rule::Free, about: "pixels; bigger is slower",
        get: |a| a.picture.as_ref().map(|p| p.size.to_string()).unwrap_or_default(),
        set: |a, v| if let Some(p) = &mut a.picture { p.size = num(v) as i32 },
    },
    Entry {
        group: KREA_2, key: "picture_steps", label: "Krea 2 steps", kind: Kind::Number(1.0, 50.0, 1.0), rule: Rule::Free, about: "more is slower",
        get: |a| a.picture.as_ref().map(|p| p.steps.to_string()).unwrap_or_default(),
        set: |a, v| if let Some(p) = &mut a.picture { p.steps = num(v) as i32 },
    },
    // --- Tag Manager ---
    number!("Tag Manager", "tag_confidence", "Tagger confidence", 0.1..=1.0 / 0.01, "lower finds more tags, and more wrong ones", a => a.settings.tag_manager.default_threshold, f32),
    Entry {
        group: "Tag Manager", key: "tag_blacklist", label: "Tag blacklist", kind: Kind::Words(MAX_WORDS), rule: Rule::Free, about: "tags the tagger leaves out, with commas",
        get: |a| a.settings.tag_manager.blacklist.clone(),
        set: |a, v| a.settings.tag_manager.blacklist = v.into(),
    },
    fact!("Tag Manager", "tagger", "Tagger model", "picked in the Tag Manager", a => a.settings.last_ai_model.clone()),
    // --- Settings → AI Training: the next run ---
    Entry {
        group: "LoRA training, next run", key: "train_preset", label: "Training preset", kind: Kind::Choice(&PRESETS), rule: Rule::Free, about: "sets steps, rate, rank and alpha too: change it first",
        get: |a| name_of(&a.settings.train.job.preset, &PRESET_OF, &PRESETS),
        set: |a, v| a.settings.train.job.apply_preset(PRESET_OF[at(&PRESETS, v)]),
    },
    Entry {
        group: "LoRA training, next run", key: "train_name", label: "LoRA name", kind: Kind::Words(60), rule: Rule::Free, about: "",
        get: |a| a.settings.train.job.lora_name.clone(),
        set: |a, v| a.settings.train.job.lora_name = v.into(),
    },
    Entry {
        group: "LoRA training, next run", key: "train_trigger", label: "Trigger word", kind: Kind::Words(60), rule: Rule::Free, about: "",
        get: |a| a.settings.train.job.trigger_word.clone(),
        set: |a, v| a.settings.train.job.trigger_word = v.into(),
    },
    number!("LoRA training, next run", "train_steps", "Total steps", 100.0..=6000.0 / 1.0, "", a => a.settings.train.job.steps, u32),
    number!("LoRA training, next run", "train_rate", "Learning rate", 0.00001..=0.0005 / 0.00001, "lower if previews look over-baked", a => a.settings.train.job.learning_rate, f32),
    number!("LoRA training, next run", "train_rank", "LoRA rank", 8.0..=128.0 / 1.0, "", a => a.settings.train.job.rank, u16),
    number!("LoRA training, next run", "train_alpha", "LoRA alpha", 4.0..=128.0 / 1.0, "", a => a.settings.train.job.alpha, u16),
    Entry {
        group: "LoRA training, next run", key: "train_resolution", label: "Max bucket resolution", kind: Kind::Choice(&RESOLUTIONS), rule: Rule::Free, about: "",
        get: |a| a.settings.train.job.resolution.to_string(),
        set: |a, v| a.settings.train.job.resolution = num(v) as u32,
    },
    number!("LoRA training, next run", "train_preview_every", "Preview every", 50.0..=1000.0 / 1.0, "steps", a => a.settings.train.job.preview_every, u32),
    number!("LoRA training, next run", "train_checkpoint_every", "Checkpoint every", 0.0..=2000.0 / 1.0, "steps; 0 with each preview", a => a.settings.train.job.checkpoint_every, u32),
    number!("LoRA training, next run", "train_repeats", "Repeats", 1.0..=20.0 / 1.0, "", a => a.settings.train.job.repeats, u32),
    number!("LoRA training, next run", "train_batch_size", "Batch size", 1.0..=8.0 / 1.0, "more needs more VRAM", a => a.settings.train.job.batch_size, u32),
    number!("LoRA training, next run", "train_accumulation", "Gradient accumulation", 1.0..=16.0 / 1.0, "", a => a.settings.train.job.grad_accum, u32),
    number!("LoRA training, next run", "train_dropout", "Network dropout", 0.0..=0.5 / 0.01, "", a => a.settings.train.job.network_dropout, f32),
    Entry {
        group: "LoRA training, next run", key: "train_optimizer", label: "Optimizer", kind: Kind::Choice(&OPTIMIZERS), rule: Rule::Free, about: "",
        get: |a| name_of(&a.settings.train.job.optimizer, &OPTIMIZER_OF, &OPTIMIZERS),
        set: |a, v| a.settings.train.job.optimizer = OPTIMIZER_OF[at(&OPTIMIZERS, v)],
    },
    switch!("LoRA training, next run", "train_previews", "Live preview while training", Free, "", a => a.settings.train.job.live_previews),
    switch!("LoRA training, next run", "train_turbo_previews", "Turbo previews", Free, "quicker previews", a => a.settings.train.job.turbo_previews),
    switch!("LoRA training, next run", "train_anti_crunch", "Anti-crunch Krea 2 Turbo lock", Free, "", a => a.settings.train.job.anti_crunch),
    switch!("LoRA training, next run", "train_subfolders", "Include subfolders", Free, "", a => a.settings.train.include_subfolders),
    // --- Settings → Link and FTP: this PC and others ---
    switch!("Link", "link_chat", "Link: AI chat", Ask, "the chat runs on the paired PC", a => a.settings.link.use_chat),
    switch!("Link", "link_images", "Link: image and video generation", Ask, "made on the paired PC", a => a.settings.link.use_gen),
    switch!("Link", "link_training", "Link: AI training", Ask, "trained on the paired PC", a => a.settings.link.use_training),
    switch!("Link", "link_pixal", "Link: 3D models", Ask, "made on the paired PC", a => a.settings.link.use_3d),
    fact!("Link", "link", "Link", "Settings → Link", a => {
        let link = &a.settings.link;
        match link.mode {
            crate::link::LinkMode::Off => "off".to_string(),
            crate::link::LinkMode::Receiver => "uses another PC's models".to_string(),
            crate::link::LinkMode::Host => {
                let shared: Vec<&str> = [
                    (link.share_chat, "chat"),
                    (link.share_images, "images"),
                    (link.share_video, "video"),
                    (link.share_files, "files"),
                    (link.share_training, "training"),
                    (link.share_3d, "3D models"),
                    (link.share_loras, "LoRA uploads"),
                ]
                .into_iter()
                .filter_map(|(on, what)| on.then_some(what))
                .collect();
                format!("this PC shares {}", if shared.is_empty() { "nothing".to_string() } else { shared.join(", ") })
            }
        }
    }),
    fact!("Link", "ftp", "FTP", "Settings → FTP / FTPS", a => on_off(a.settings.ftp_enabled)),
];

impl Entry {
    /// It is there to be seen: the picture settings only where there are
    /// pictures.
    fn shown(&self, app: &App) -> bool {
        self.group != KREA_2 || app.picture.is_some()
    }

    /// The values it takes, as the list has them (a switch's go without
    /// saying: the rules do).
    fn takes(&self) -> String {
        match self.kind {
            Kind::Switch | Kind::Fact | Kind::Words(_) => String::new(),
            Kind::Number(lo, hi, step) => format!("{} to {}", number(lo, step), number(hi, step)),
            Kind::Choice(names) => names.join(" | "),
            Kind::Model => models().join(" | "),
            Kind::Colour(true) => "auto | #rrggbb".to_string(),
            Kind::Colour(false) => "#rrggbb".to_string(),
            Kind::Scale => {
                let steps: Vec<String> = UI_SCALE_STEPS.iter().map(|s| format!("{}%", (s * 100.0).round())).collect();
                format!("auto | {}", steps.join(" | "))
            }
        }
    }
}

/// The chat models that can be switched to: the downloaded ones, by name.
fn models() -> Vec<&'static str> {
    GemmaModel::ALL.into_iter().filter(|m| m.installed()).map(|m| m.label()).collect()
}

/// The list as the character is shown it: every setting with its value now,
/// by group.
pub fn list(app: &App) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let mut group = "";
    for e in ENTRIES.iter().filter(|e| e.shown(app)) {
        if e.group != group {
            group = e.group;
            let _ = writeln!(out, "{group}:");
        }
        let value = (e.get)(app);
        let value = if value.trim().is_empty() { "(empty)".to_string() } else { super::advanced::one_line(&value, MAX_WORDS) };
        let _ = write!(out, "- {} = {value}", e.key);
        let takes = e.takes();
        if !takes.is_empty() {
            let _ = write!(out, " [{takes}]");
        }
        match e.rule {
            Rule::Free => {}
            Rule::Ask => out.push_str(" (ask)"),
            Rule::AskOff => out.push_str(" (ask to switch off)"),
            Rule::Look => out.push_str(" (look only)"),
        }
        if !e.about.is_empty() {
            let _ = write!(out, ": {}", e.about);
        }
        out.push('\n');
    }
    out
}

/// Letters and digits only, in lower case: how names are compared.
fn key_of(text: &str) -> String {
    text.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// The setting a line names: by its key, or by its name in the app.
fn find(app: &App, named: &str) -> Option<&'static Entry> {
    let wanted = key_of(named);
    let mut shown = ENTRIES.iter().filter(|e| e.shown(app));
    shown.clone().find(|e| key_of(e.key) == wanted).or_else(|| shown.find(|e| key_of(e.label) == wanted))
}

/// Colours by name, for a model that says "blue" rather than `#4080ff`.
const COLOURS: [(&str, [u8; 3]); 26] = [
    ("white", [255, 255, 255]),
    ("black", [0, 0, 0]),
    ("grey", [128, 128, 128]),
    ("gray", [128, 128, 128]),
    ("silver", [192, 192, 192]),
    ("red", [220, 50, 47]),
    ("maroon", [128, 0, 32]),
    ("orange", [240, 140, 40]),
    ("coral", [255, 127, 80]),
    ("peach", [255, 203, 164]),
    ("gold", [230, 180, 40]),
    ("yellow", [245, 215, 60]),
    ("beige", [235, 222, 198]),
    ("lime", [150, 220, 60]),
    ("green", [60, 170, 90]),
    ("mint", [150, 230, 190]),
    ("teal", [0, 140, 140]),
    ("turquoise", [64, 205, 200]),
    ("cyan", [50, 200, 235]),
    ("blue", [64, 140, 255]),
    ("navy", [20, 30, 80]),
    ("purple", [130, 70, 200]),
    ("violet", [150, 110, 255]),
    ("lavender", [200, 180, 250]),
    ("pink", [255, 130, 180]),
    ("brown", [130, 85, 50]),
];

fn colour(text: &str) -> Option<[u8; 3]> {
    let text = text.trim().to_lowercase();
    if let Some(c) = rgb(&text) {
        return Some(c);
    }
    // rgb(12, 34, 56), or just the three numbers.
    let parts: Vec<&str> = text.trim_start_matches("rgb").trim_matches(['(', ')', ' ']).split(',').map(str::trim).collect();
    if let [r, g, b] = parts.as_slice() {
        return Some([r.parse().ok()?, g.parse().ok()?, b.parse().ok()?]);
    }
    let words: Vec<&str> = text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    let (_, base) = COLOURS.iter().find(|(name, _)| words.contains(name))?;
    let mix = |to: f32, by: f32| base.map(|c| (f32::from(c) + (to - f32::from(c)) * by).round() as u8);
    Some(match words.first() {
        Some(&("light" | "pale" | "soft" | "pastel")) => mix(255.0, 0.45),
        Some(&("dark" | "deep")) => mix(0.0, 0.45),
        _ => *base,
    })
}

/// What a line asks a setting to be, as a value it takes — or why it can't
/// be that.
fn read(entry: &Entry, raw: &str) -> Result<String, String> {
    let raw = raw.trim().trim_matches(['"', '\'', '`', '“', '”']).trim();
    let wanted = key_of(raw);
    let choose = |names: &[&str]| -> Result<String, String> {
        // By its name, or by the one name that starts with what was written.
        let exact = names.iter().find(|n| key_of(n) == wanted);
        let mut starts = names.iter().filter(|n| !wanted.is_empty() && key_of(n).starts_with(&wanted));
        let only = starts.next().filter(|_| starts.next().is_none());
        exact.or(only).map(|n| n.to_string()).ok_or_else(|| format!("it can be {}, not \"{raw}\"", names.join(", ")))
    };
    match entry.kind {
        Kind::Fact => Err("it can only be looked at from here".to_string()),
        Kind::Switch => match wanted.as_str() {
            "on" | "yes" | "true" | "enable" | "enabled" | "1" => Ok("on".to_string()),
            "off" | "no" | "false" | "disable" | "disabled" | "0" => Ok("off".to_string()),
            _ => Err(format!("it can be on or off, not \"{raw}\"")),
        },
        Kind::Number(lo, hi, step) => {
            // "+50" is a change, not a value: what it comes to is a guess.
            let relative = raw.starts_with(['+', '-']);
            let digits: String = raw
                .replace(',', "")
                .chars()
                .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '-'))
                .collect();
            // ("400e" is what "400 each" starts with; "1e-4" is a number.)
            let value = digits.parse::<f64>().or_else(|_| digits.trim_end_matches(['e', 'E', '-', '.']).parse());
            match value {
                Ok(v) if !relative && v.is_finite() => {
                    let snapped = lo + ((v.clamp(lo, hi) - lo) / step).round() * step;
                    Ok(number(snapped.clamp(lo, hi), step))
                }
                _ => Err(format!("it needs a number from {} to {}, not \"{raw}\"", number(lo, step), number(hi, step))),
            }
        }
        Kind::Choice(names) => choose(names),
        Kind::Model => {
            let installed = models();
            if let Some(m) = GemmaModel::ALL.into_iter().find(|m| key_of(m.label()) == wanted && !m.installed()) {
                return Err(format!("{} isn't downloaded yet — get it in Settings → AI Model", m.label()));
            }
            if installed.is_empty() {
                return Err("no chat model is downloaded to this PC".to_string());
            }
            choose(&installed)
        }
        Kind::Colour(auto) => {
            if auto && matches!(wanted.as_str(), "auto" | "default" | "off" | "none" | "theme" | "reset") {
                return Ok("auto".to_string());
            }
            colour(raw).map(hex).ok_or_else(|| format!("it needs a colour like #4080ff, not \"{raw}\""))
        }
        Kind::Scale => {
            if matches!(wanted.as_str(), "auto" | "automatic" | "default") {
                return Ok("auto".to_string());
            }
            let v = raw.trim_end_matches(['%', 'x', ' ']).trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
            let v = v.ok_or_else(|| format!("it needs auto or a percentage, not \"{raw}\""))?;
            // (1.25 and 125% are the same.)
            let v = if v < 10.0 { v } else { v / 100.0 };
            let step = UI_SCALE_STEPS.into_iter().min_by(|a, b| (a - v).abs().total_cmp(&(b - v).abs())).unwrap_or(1.0);
            Ok(format!("{}%", (step * 100.0).round()))
        }
        Kind::Words(most) => {
            let words = super::advanced::one_line(raw, most);
            if words == "(empty)" { Ok(String::new()) } else { Ok(words) }
        }
    }
}

/// A change a line asks for, worked out but not made.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub key: &'static str,
    pub label: &'static str,
    pub from: String,
    pub to: String,
    /// What puts it back ([`restore`]).
    pub back: String,
    /// The user has to allow it.
    pub ask: bool,
}

/// The preset sets four other settings with it, so what puts it back is the
/// whole of the next run's settings.
const PRESET: &str = "train_preset";

/// Work out the change a line asks for: which setting, and from what to
/// what. Nothing is changed.
pub fn plan(app: &App, named: &str, raw: &str) -> Result<Plan, String> {
    let entry = find(app, named).ok_or("there's no such setting")?;
    if entry.rule == Rule::Look {
        return Err("it can only be changed by you, in Settings".to_string());
    }
    let from = (entry.get)(app);
    // (The list showed the character only the start of it.)
    if let Kind::Words(most) = entry.kind
        && from.chars().count() > most
    {
        return Err("it's too long to change from here".to_string());
    }
    let to = read(entry, raw)?;
    let back = if entry.key == PRESET {
        serde_json::to_string(&app.settings.train.job).unwrap_or_default()
    } else {
        from.clone()
    };
    let ask = match entry.rule {
        Rule::Ask => true,
        Rule::AskOff => to == "off",
        Rule::Free | Rule::Look => false,
    };
    Ok(Plan { key: entry.key, label: entry.label, from, to, back, ask })
}

/// The name in the app of the setting a line names, if there is one.
pub fn label(app: &App, named: &str) -> Option<&'static str> {
    find(app, named).map(|e| e.label)
}

/// `key` is one of the character's own settings, kept with it.
pub fn is_role_play(key: &str) -> bool {
    ENTRIES.iter().any(|e| e.key == key && e.group == ROLE_PLAY)
}

/// Make a change that was planned.
pub fn apply(app: &mut App, key: &str, to: &str) {
    if let Some(entry) = ENTRIES.iter().find(|e| e.key == key) {
        (entry.set)(app, to);
    }
}

/// Undo one: the setting as it was before ([`Plan::back`]).
pub fn restore(app: &mut App, key: &str, back: &str) {
    if key == PRESET {
        if let Ok(job) = serde_json::from_str(back) {
            app.settings.train.job = job;
        }
    } else {
        apply(app, key, back);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    struct Rig {
        settings: Settings,
        rp: RoleplayState,
        picture: PictureSettings,
    }

    impl Rig {
        fn new() -> Rig {
            Rig {
                settings: Settings::default(),
                rp: RoleplayState { ai_name: "Mira".into(), user_name: "Andrew".into(), ..Default::default() },
                picture: PictureSettings { size: 1024, steps: 8 },
            }
        }

        fn app(&mut self) -> App<'_> {
            App { settings: &mut self.settings, rp: &mut self.rp, picture: Some(&mut self.picture) }
        }

        fn plan(&mut self, key: &str, raw: &str) -> Result<Plan, String> {
            plan(&self.app(), key, raw)
        }

        /// What a line asks for, done.
        fn change(&mut self, key: &str, raw: &str) -> Plan {
            let plan = self.plan(key, raw).unwrap_or_else(|why| panic!("{key} = {raw}: {why}"));
            apply(&mut self.app(), plan.key, &plan.to);
            plan
        }

        /// Everything the list can touch, to compare.
        fn state(&self) -> (serde_json::Value, String, PictureSettings) {
            (serde_json::to_value(&self.settings).unwrap(), serde_json::to_string(&self.rp).unwrap(), self.picture)
        }
    }

    /// A value other than the one it has, for each kind.
    fn another(e: &Entry, now: &str) -> String {
        match e.kind {
            Kind::Switch => if now == "on" { "off" } else { "on" }.to_string(),
            Kind::Number(lo, hi, step) => if num(now) == lo { number(hi, step) } else { number(lo, step) },
            Kind::Choice(names) => names.iter().find(|n| **n != now).unwrap().to_string(),
            Kind::Colour(_) => "#123456".to_string(),
            Kind::Scale => "125%".to_string(),
            Kind::Words(_) => "something else".to_string(),
            Kind::Model | Kind::Fact => now.to_string(),
        }
    }

    /// Each setting that can be changed is what it was asked to be, touches
    /// nothing else, and goes back exactly.
    #[test]
    fn every_change_is_made_and_undone() {
        for e in ENTRIES.iter().filter(|e| e.rule != Rule::Look && !matches!(e.kind, Kind::Model)) {
            let mut rig = Rig::new();
            let (before, now) = (rig.state(), (e.get)(&rig.app()));
            let to = another(e, &now);
            let plan = rig.change(e.key, &to);
            assert_eq!((plan.from.as_str(), plan.to.as_str()), (now.as_str(), to.as_str()), "{}", e.key);
            assert_eq!((e.get)(&rig.app()), to, "{}", e.key);
            assert_ne!(rig.state(), before, "{} changed nothing", e.key);
            restore(&mut rig.app(), plan.key, &plan.back);
            assert_eq!((e.get)(&rig.app()), now, "{} isn't back", e.key);
            // (A colour or a size that was automatic keeps the one it had
            // been given, unused, as its own control does.)
            if !matches!(e.kind, Kind::Colour(_) | Kind::Scale) {
                assert_eq!(rig.state(), before, "{} left something changed", e.key);
            }
        }
    }

    /// The keys are each setting's own, and plain enough to be copied.
    #[test]
    fn keys_are_unique_and_plain() {
        let keys: BTreeSet<&str> = ENTRIES.iter().map(|e| e.key).collect();
        assert_eq!(keys.len(), ENTRIES.len());
        assert!(keys.iter().all(|k| k.chars().all(|c| c.is_ascii_lowercase() || c == '_')));
        // A key never reads as another setting's name in the app.
        for e in ENTRIES {
            let mut rig = Rig::new();
            assert_eq!(find(&rig.app(), e.key).unwrap().key, e.key);
        }
    }

    /// A setting the app gains is either in the list or left out here, on
    /// purpose.
    #[test]
    fn every_setting_is_listed_or_left_out_on_purpose() {
        // Whether each is reached is found by changing everything there is.
        let mut rig = Rig::new();
        let before = serde_json::to_value(&rig.settings).unwrap();
        for e in ENTRIES.iter().filter(|e| e.rule != Rule::Look && !matches!(e.kind, Kind::Model)) {
            let now = (e.get)(&rig.app());
            rig.change(e.key, &another(e, &now));
        }
        let after = serde_json::to_value(&rig.settings).unwrap();
        const LEFT_OUT: &[(&str, &str)] = &[
            ("ai_chat", "leaves the chat the character is in"),
            ("ai_krea_prompts", "leaves role play"),
            ("ai_tag_images", "leaves role play"),
            ("ai_assistant_model", "the user's own answer"),
            ("gen_uses", "a count nothing shows"),
            ("ai_gemma_model", "listed (chat_model): only downloaded models can be switched to"),
            ("ai_voice_ref_audio", "a file path"),
            ("ai_voice_ref_text", "goes with the file"),
            ("last_ai_model", "looked at (tagger)"),
            ("liquid_glass", "how the theme is saved"),
            ("glass_black_hole", "how the backdrop is saved"),
            ("liquid_black_hole", "how the backdrop is saved"),
            ("input_folder", "looked at (folders)"),
            ("output_folder", "looked at (folders)"),
            ("ftp_enabled", "looked at (ftp)"),
            ("ftp_host", "an address"),
            ("ftp_port", "an address"),
            ("ftp_user", "a sign-in"),
            ("ftp_secure", "a sign-in's safety"),
            ("dismissed_app_version", "a badge"),
            ("dismissed_comfy_version", "a badge"),
        ];
        let left_out: BTreeSet<&str> = LEFT_OUT.iter().map(|(k, _)| *k).collect();
        #[cfg(not(feature = "avif"))]
        let left_out: BTreeSet<&str> = left_out.into_iter().chain(["enable_extended_formats"]).collect();
        for (field, was) in before.as_object().unwrap() {
            let listed = after[field] != *was;
            assert!(listed != left_out.contains(field.as_str()), "`{field}`: listed={listed} — see LEFT_OUT");
        }
    }

    /// Nothing private is in what the character is shown (which goes to the
    /// paired PC when the chat runs there).
    #[test]
    fn the_list_has_no_addresses_paths_or_sign_ins() {
        let mut rig = Rig::new();
        let s = &mut rig.settings;
        (s.input_folder, s.output_folder) = ("C:/secret-in".into(), "C:/secret-out".into());
        (s.ftp_host, s.ftp_user) = ("secret-host".into(), "secret-user".into());
        (s.link.host_addr, s.link.received_folder) = ("secret-addr".into(), "C:/secret-received".into());
        (s.ai_voice_ref_audio, s.ai_voice_ref_text) = ("C:/secret.wav".into(), "secret words".into());
        s.train.dataset_folder = "C:/secret-images".into();
        s.train.preferred_host_key = "secret-key".into();
        let list = list(&rig.app());
        assert!(!list.contains("secret"), "{list}");
        assert!(list.contains("input folder set"));
    }

    /// The list is short enough to go with every message.
    #[test]
    fn the_list_is_short() {
        let mut rig = Rig::new();
        let list = list(&rig.app());
        println!("{list}\n{} characters", list.len());
        assert!(list.len() < 6400, "{} characters", list.len());
        assert!(list.contains("- theme = dark [dark | light | space | aurora | glass | liquid glass]"));
        assert!(list.contains("- confirm_delete = on (ask to switch off)"));
        // Nothing to make pictures with, nothing to set about them.
        rig.settings.show_stats = false;
        let mut app = rig.app();
        app.picture = None;
        let list = super::list(&app);
        assert!(!list.contains("picture_size") && list.contains("- show_stats = off"));
        assert!(plan(&app, "picture_size", "1024").is_err());
    }

    /// What a model writes, however it writes it.
    #[test]
    fn values_are_read_generously() {
        let mut rig = Rig::new();
        for (key, raw, to) in [
            ("show_stats", "Off", "off"),
            ("Show CPU / RAM stats", "disabled", "off"),
            ("hd_thumbnails", "yes", "on"),
            ("thumbnail_size", "250 px", "250"),
            ("thumbnail_size", "9999", "400"),
            ("thumbnail_size", "1", "120"),
            ("thumbnail size", "123", "120"),
            ("max_reply_length", "4,000", "4032"),
            ("temperature", "0.7", "0.70"),
            ("train_rate", "5e-5", "0.00005"),
            ("theme", "Liquid Glass", "liquid glass"),
            ("theme", "`light`", "light"),
            ("Colour theme", "\"Space\"", "space"),
            ("liquid_glass_backdrop", "flowing", "flowing colours"),
            ("liquid_glass_backdrop", "Black Hole", "black hole"),
            ("glass_backdrop", "black hole", "black hole"),
            ("interface_size", "Auto", "auto"),
            ("interface_size", "120%", "125%"),
            ("interface_size", "1.5", "150%"),
            ("orb_colour", "#FF8800", "#ff8800"),
            ("orb_colour", "rgb(1, 2, 3)", "#010203"),
            ("orb_colour", "blue", "#408cff"),
            ("orb_colour", "default", "auto"),
            ("glass_background", "dark blue", "#234d8c"),
            ("voice", "male, low pitch,\nBritish accent", "male, low pitch, British accent"),
        ] {
            assert_eq!(rig.plan(key, raw).map(|p| p.to), Ok(to.to_string()), "{key} = {raw}");
        }
        for (key, raw) in [
            ("show_stats", "maybe"),
            ("thumbnail_size", "+50"),
            ("thumbnail_size", "bigger"),
            ("theme", "sepia"),
            // Which of the two?
            ("theme", "l"),
            ("glass_backdrop", "flowing colours"),
            ("glass_background", "auto"),
            ("orb_colour", "sparkly"),
            ("interface_size", "huge"),
            ("chat_model", "GPT"),
            ("password", "hunter2"),
            ("ftp", "on"),
            ("link", "host"),
            ("folders", "C:/"),
        ] {
            assert!(rig.plan(key, raw).is_err(), "{key} = {raw}");
        }
    }

    /// What guards the user's files, leaves this PC or remembers them waits
    /// for their click; the rest doesn't.
    #[test]
    fn some_changes_are_asked_for() {
        let mut rig = Rig::new();
        assert!(rig.plan("confirm_delete", "off").unwrap().ask);
        assert!(!rig.plan("confirm_delete", "on").unwrap().ask);
        for key in ["memory", "web_research", "link_chat", "link_images", "link_training", "link_pixal"] {
            assert!(rig.plan(key, "on").unwrap().ask && rig.plan(key, "off").unwrap().ask, "{key}");
        }
        assert!(!rig.plan("theme", "light").unwrap().ask);
    }

    /// A preset takes its steps, rate, rank and alpha with it, and Undo puts
    /// back the ones the user had set themselves.
    #[test]
    fn undoing_a_preset_puts_the_users_numbers_back() {
        let mut rig = Rig::new();
        rig.change("train_steps", "1730");
        rig.change("train_rank", "48");
        let before = rig.state();
        let plan = rig.change("train_preset", "style");
        assert_eq!((rig.settings.train.job.steps, rig.settings.train.job.alpha), (1200, 16));
        restore(&mut rig.app(), plan.key, &plan.back);
        assert_eq!(rig.state(), before);
    }
}
