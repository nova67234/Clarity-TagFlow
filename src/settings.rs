//! The settings window — opened from the top-bar gear. Holds user-tweakable
//! preferences; the relevant panels read these fields each frame. Persisted
//! across runs via eframe's storage (see `main.rs`).

use eframe::egui;

use crate::left_panel_settings::MediaFilter;
use crate::similar::{self, Have};
use crate::slider::PillSlider;
use crate::theme::{Backdrop, Theme, EDGE, FLOAT, MUTED, PANEL, TEXT};

mod glass_switch;

/// Key under which the settings are saved in eframe's persistent storage.
pub const STORAGE_KEY: &str = "clarity_tagflow_settings";

/// Which tab of the settings window is shown. Never persisted — resets to
/// `General` each launch.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SettingsTab {
    #[default]
    General,
    /// General's Advanced settings page: opened from its row there, with a
    /// button back; not in the sidebar.
    Advanced,
    Appearance,
    AiModel,
    AiTraining,
    Link,
    Ftp,
    Updates,
}

/// Ask for the settings window at `tab`, from somewhere that hasn't got the
/// settings at hand: the app takes it on its next frame ([`tab_asked_for`]).
pub(crate) fn ask_for_tab(ctx: &egui::Context, tab: SettingsTab) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::new("settings_tab_asked_for"), Some(tab)));
    ctx.request_repaint();
}

/// The tab [`ask_for_tab`] was called for, once.
pub(crate) fn tab_asked_for(ctx: &egui::Context) -> Option<SettingsTab> {
    ctx.data_mut(|d| d.get_temp_mut_or_default::<Option<SettingsTab>>(egui::Id::new("settings_tab_asked_for")).take())
}

/// The overall UI layout: the classic three panels, or a full-window gallery.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, PartialEq, Eq, Default)]
pub enum Layout {
    /// Browser (left) · viewer (centre) · details (right).
    #[default]
    Panels,
    /// A full-window masonry grid of the open folder's images.
    Gallery,
}

/// User preferences. Lives on `ViewerApp` and is persisted across runs via
/// eframe's storage (see `main.rs`). `#[serde(default)]` lets older saved files
/// gain new fields gracefully.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Whether the settings window is currently shown (never persisted).
    #[serde(skip)]
    pub open: bool,
    /// Which tab is shown (never persisted).
    #[serde(skip)]
    pub tab: SettingsTab,
    /// How many neighbouring images the centre viewer decodes ahead of time,
    /// on each side, for smoother arrow-key navigation.
    pub prefetch_radius: usize,
    /// Free a thumbnail's GPU texture as soon as it scrolls off-screen (lowest
    /// memory) instead of keeping an LRU cache (smoother scroll-back).
    pub unload_offscreen_thumbs: bool,
    /// Largest height (px) a thumbnail tile can take in the browser.
    pub thumbnail_size: f32,
    /// Decode browser thumbnails at a higher resolution for crisper tiles
    /// (uses more memory and CPU).
    pub hd_thumbnails: bool,
    /// Ask for confirmation before deleting an image and its sidecar.
    pub confirm_before_delete: bool,
    /// Live file updates: images saved into the open folder join the browser
    /// as they arrive (and ones deleted elsewhere leave), without changing the
    /// selection or the image on show. See `src/live_folder.rs`.
    pub live_file_updates: bool,
    /// Advanced settings: Find Issues can also turn videos into images
    /// (src/scan/frames.rs), and the viewer has a button that looks for
    /// similar images (src/similar.rs).
    pub advanced_tools: bool,
    /// What finds similar images, and the downloads of the models for it
    /// started from the Advanced settings page (never persisted).
    pub similar_model: crate::similar::Pick,
    #[serde(skip)]
    pub similar_downloads: crate::similar::Downloads,
    /// Advanced settings' "Save location", while its page is open.
    #[serde(skip)]
    pub save_place: crate::save_place::view::Page,
    /// Recognise extended image formats (AVIF / HEIC / RAW) that rely on heavy C-library
    /// decoders. Off by default. Only has an effect when the app was *built* with
    /// the matching support compiled in (the `avif` / `heic` cargo features);
    /// otherwise opening one shows a "couldn't load" notice.
    pub enable_extended_formats: bool,
    /// The last AI tagger model selected in the Tag Manager, restored on launch
    /// so the user doesn't have to re-pick it each run.
    pub last_ai_model: String,
    /// Tag Manager preferences (the gear popup). Values apply live and are
    /// auto-saved here — the popup has no Save/Cancel buttons.
    pub tag_manager: crate::tag_manager_settings::TagManagerSettings,
    /// AI Chat mode: the main view swaps the three panels for a full-window
    /// chat with the local model (src/ai_chat.rs). Toggled from the AI Model
    /// tab; the top bar stays.
    pub ai_chat: bool,
    /// OmniVoice "voice design" description used by the chat's Listen buttons
    /// (gender, age, pitch, style, accent — free text).
    pub ai_voice_style: String,
    /// Auto-speak: read every finished AI reply aloud (tools menu toggle).
    pub ai_auto_speak: bool,
    /// Detailed vision: the chat's newest image goes to the model as the full
    /// picture plus overlapping close-up sections (tools menu toggle).
    pub ai_detailed_vision: bool,
    /// Krea 2 prompts: the chat turns pictures and ideas into Krea 2
    /// text-to-image prompts (tools menu toggle; implies detailed vision).
    pub ai_krea_prompts: bool,
    /// The work assistant (src/assistant.rs): the chat model as a pill in the
    /// top bar, over the app, that can look, open places and generate when
    /// asked (Settings → AI Model).
    pub ai_assistant: bool,
    /// The chat model and the image model take turns on the graphics card:
    /// the chat model steps aside while the assistant has an image generated
    /// (it loads again with the next message), and an idle ComfyUI stops
    /// before the chat model loads. Off for a card with room for both.
    pub ai_assistant_swap: bool,
    /// The Text to Image model the user picked when the assistant asked
    /// which to use — asked once, when it had nothing else to choose by
    /// (`assistant::choose_model`). Its key, as in `gen_uses`.
    pub ai_assistant_model: Option<String>,
    /// How many runs the user has started with each generation model, by
    /// its key ("krea2", "sdxl"…). Nothing shows it: the assistant takes the
    /// most used image model for the user's usual one.
    pub gen_uses: std::collections::BTreeMap<String, u32>,
    /// Remember across chats (AI Settings → Memory): the AI keeps long-term
    /// memories (src/memory.rs) and looks them up when they're useful.
    pub ai_memory_enabled: bool,
    /// Tag images: the chat becomes a tagging view — the image, the chat and
    /// the Tag Manager — and the AI can change tags (Tools menu toggle;
    /// src/ai_tagging.rs).
    pub ai_tag_images: bool,
    /// Web research: the chat looks each message up on the web before it
    /// answers, and saves notes of every lookup (Tools menu toggle;
    /// src/research.rs). Its own settings are kept apart, with the keys.
    pub ai_web_research: bool,
    /// Which local model the AI chat runs (Gemma E4B / 27B / 31B, Qwen3-VL
    /// 8B / 30B Thinking).
    pub ai_gemma_model: crate::llm::GemmaModel,
    /// Image detail for Gemma 4 (vision tokens per image). A request — the
    /// AI runs the highest level the GPU can safely handle.
    pub ai_image_detail: crate::llm::ImageDetail,
    /// AI chat sampling knobs (temperature, top-k/p, reply length) — edited
    /// from the gear in the AI Chat's Tools menu.
    pub ai_gen: crate::llm::GenParams,
    /// Voice cloning: path to a short reference recording (empty = none —
    /// the description above is used instead).
    pub ai_voice_ref_audio: String,
    /// Word-for-word transcript of the reference recording (cloning quality
    /// hangs on this matching the audio).
    pub ai_voice_ref_text: String,
    /// The active app colour theme (Dark / Light). Applied on launch and live
    /// whenever changed from the Appearance tab. Liquid Glass is saved as
    /// Glass plus `liquid_glass`: a build that doesn't know Liquid Glass then
    /// still loads these settings (in Glass) instead of failing on the name
    /// and starting over with none of them.
    #[serde(serialize_with = "theme_on_disk")]
    pub theme: Theme,
    /// The overall UI layout (classic panels, or full-window gallery).
    pub layout: Layout,
    /// Background colour (sRGB) for the Glass theme — painted behind its
    /// translucent panels. Independent of the panel colours, so changing it
    /// recolours the background without restyling the glass.
    pub glass_bg: [u8; 3],
    /// Which animated backdrop the Glass theme paints over `glass_bg`. The
    /// black hole is saved as the starfield plus `glass_black_hole`: a build
    /// that doesn't know it then still loads these settings, as with `theme`.
    #[serde(serialize_with = "backdrop_on_disk")]
    pub glass_backdrop: Backdrop,
    /// Light-mode Glass: the frosted panels turn translucent white with dark-grey
    /// text/icons. Off keeps the original dark glass. Liquid Glass uses it too.
    pub glass_light: bool,
    /// The backdrop Liquid Glass paints over `glass_bg` (its own, so each
    /// glass theme keeps its pick): flowing colours by default, which real
    /// glass shows off best. Only Liquid Glass offers those, so a build
    /// without them never finds them in `glass_backdrop`. The black hole is
    /// saved as the starfield plus `liquid_black_hole`.
    #[serde(serialize_with = "backdrop_on_disk")]
    pub liquid_backdrop: Backdrop,
    /// In the saved file only: the theme is Liquid Glass, saved as Glass
    /// (see `theme`). Set by [`Settings::for_saving`], read back by
    /// [`Settings::loaded`].
    liquid_glass: bool,
    /// In the saved file only: the backdrop is the black hole, saved as the
    /// starfield (see `glass_backdrop`), in Glass and in Liquid Glass.
    glass_black_hole: bool,
    liquid_black_hole: bool,
    /// Use a custom colour for the AI chat's message text instead of the theme's
    /// text colour — for theme combinations where the chat is hard to read
    /// (e.g. light text over Aurora's bright glow). Edited in the Appearance tab.
    pub ai_chat_text_enabled: bool,
    /// The custom AI-chat text colour (sRGB), used when the switch above is on.
    pub ai_chat_text: [u8; 3],
    /// Custom tint for the icons in the AI chat's conversation area (copy,
    /// retry, listen, edit, …). The composer (message box) and icons
    /// elsewhere in the app keep the theme's tint.
    pub ai_chat_icon_enabled: bool,
    /// The custom AI-chat icon colour (sRGB), used when the switch above is on.
    pub ai_chat_icon: [u8; 3],
    /// Custom accent for the glowing AI orb (top bar, chat thinking rows).
    pub ai_orb_color_enabled: bool,
    /// The custom orb colour (sRGB), used when the switch above is on.
    pub ai_orb_color: [u8; 3],
    /// Loop videos: restart playback from the beginning when a video reaches its
    /// end. Read by the embedded video player when a clip starts.
    pub loop_video: bool,
    /// Play a muted, looping live preview on each visible video thumbnail while
    /// it's in view (stops when scrolled away). Off shows only the static poster.
    pub video_thumbnail_play: bool,
    /// The last Input folder loaded into the browser, reopened automatically
    /// on launch. Kept up to date by `load_folder` and emptied by the folder
    /// popup's "Clear Input".
    pub input_folder: String,
    /// Where the Move button (Details & Actions) sends images. Picked in the
    /// folder button's popup; empty falls back to asking with a folder dialog
    /// on every move.
    pub output_folder: String,
    /// FTP mode: the top bar's folder button becomes a remote FTP/FTPS browser
    /// (see `src/ftp.rs`) instead of the local folder picker.
    pub ftp_enabled: bool,
    /// FTP server host (no scheme, e.g. "ftp.example.com" or "192.168.1.10").
    pub ftp_host: String,
    /// FTP control port (21 unless the server says otherwise).
    pub ftp_port: u16,
    /// FTP username; empty logs in as "anonymous".
    pub ftp_user: String,
    /// Upgrade the connection to FTPS (explicit TLS) before logging in.
    pub ftp_secure: bool,
    /// Show the live CPU / RAM graphs in the top bar. Off gives a cleaner bar (and
    /// skips the periodic system sampling).
    pub show_stats: bool,
    /// Let floating popups (Civitai settings, LoRA picker, image detail view, Find
    /// Issues) be dragged around and remember where they were left between runs.
    /// Off pins them to their original spot. Modal dialogs (Settings / Backup /
    /// delete confirm) are always fixed regardless.
    pub movable_popups: bool,
    /// Which media type the browser is narrowed to (Filter tab). Not persisted —
    /// resets to `All` each launch, matching the Java filter dialog, so a stored
    /// "Favorites" can't make the browser look empty after a restart.
    #[serde(skip)]
    pub media_filter: MediaFilter,
    /// The app release tag the user dismissed the update badge for, so the red dot
    /// stays hidden until a newer release appears. Empty = nothing dismissed.
    pub dismissed_app_version: String,
    /// Same, for the dismissed ComfyUI release tag.
    pub dismissed_comfy_version: String,
    /// Interface size multiplier (1.0 = 100%). Ignored while `ui_scale_auto` is on.
    pub ui_scale: f32,
    /// Pick the interface size from the monitor's resolution, so the app isn't
    /// tiny on large desktop screens running at 100% OS scaling.
    pub ui_scale_auto: bool,
    /// Link (Settings → Link): host this PC's models for another PC, or use
    /// another PC's (src/link.rs).
    pub link: crate::link::LinkSettings,
    /// AI Training (Settings → AI Training): Krea 2 LoRA trainer settings and
    /// Link VRAM auto-routing preference (src/train.rs).
    pub train: crate::train::TrainSettings,
}

/// The interface size steps offered in Settings > Appearance.
pub const UI_SCALE_STEPS: [f32; 8] = [0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5];

/// Interface size picked for the current monitor when "Auto" is on.
///
/// The OS's own display scaling is already applied by egui, so this only adds
/// extra size when the screen is large in *OS logical* pixels, i.e. a 1440p or
/// 4K desktop monitor left at 100-125% scaling. A laptop at its usual 125-150%
/// scaling stays at 100%, so the layout you designed there is unchanged.
pub fn auto_ui_scale(ctx: &egui::Context) -> f32 {
    let (monitor, native) = ctx.input(|i| {
        let vp = i.viewport();
        (vp.monitor_size, vp.native_pixels_per_point)
    });
    let (Some(monitor), Some(native)) = (monitor, native) else {
        return 1.0;
    };
    // `monitor_size` is in points *including* our current zoom, so convert back
    // to physical pixels and then to OS logical pixels. This keeps the result
    // stable no matter what zoom is currently applied (no feedback loop).
    // Use the short side so ultrawide monitors are judged by their height.
    let physical_h = monitor.x.min(monitor.y) * ctx.pixels_per_point();
    let logical_h = physical_h / native.max(0.5);
    match logical_h {
        h if h >= 2000.0 => 1.5,  // 4K at 100%
        h if h >= 1700.0 => 1.25, // 4K at 125%
        h if h >= 1400.0 => 1.1,  // 1440p at 100%, 4K at 150%
        _ => 1.0,
    }
}

/// The interface size that should be applied right now.
pub fn effective_ui_scale(ctx: &egui::Context, settings: &Settings) -> f32 {
    let s = if settings.ui_scale_auto { auto_ui_scale(ctx) } else { settings.ui_scale };
    s.clamp(0.75, 3.0)
}

impl Settings {
    /// The backdrop the active glass theme paints: Liquid Glass has its own.
    pub fn backdrop(&self) -> Backdrop {
        if self.theme == Theme::LiquidGlass { self.liquid_backdrop } else { self.glass_backdrop }
    }

    /// The settings as loaded from the saved file: Liquid Glass and the
    /// black hole back from how they're saved (see `theme`).
    pub fn loaded(mut self) -> Settings {
        if self.liquid_glass && self.theme == Theme::Glass {
            self.theme = Theme::LiquidGlass;
        }
        for (hole, backdrop) in [
            (self.glass_black_hole, &mut self.glass_backdrop),
            (self.liquid_black_hole, &mut self.liquid_backdrop),
        ] {
            if hole && *backdrop == Backdrop::Starfield {
                *backdrop = Backdrop::BlackHole;
            }
        }
        self
    }

    /// The settings, ready to save (see `theme`).
    pub fn for_saving(&mut self) -> &Settings {
        self.liquid_glass = self.theme == Theme::LiquidGlass;
        self.glass_black_hole = self.glass_backdrop == Backdrop::BlackHole;
        self.liquid_black_hole = self.liquid_backdrop == Backdrop::BlackHole;
        self
    }
}

/// How [`Settings::theme`] is saved: Liquid Glass as Glass (see there).
fn theme_on_disk<S: serde::Serializer>(theme: &Theme, s: S) -> Result<S::Ok, S::Error> {
    use serde::Serialize as _;
    match theme {
        Theme::LiquidGlass => Theme::Glass,
        other => *other,
    }
    .serialize(s)
}

/// How the backdrops are saved: the black hole as the starfield (see
/// [`Settings::glass_backdrop`]).
fn backdrop_on_disk<S: serde::Serializer>(backdrop: &Backdrop, s: S) -> Result<S::Ok, S::Error> {
    use serde::Serialize as _;
    match backdrop {
        Backdrop::BlackHole => Backdrop::Starfield,
        other => *other,
    }
    .serialize(s)
}

/// Defaults the Viewer/Browser sliders also mark with their notch.
const DEFAULT_PREFETCH_RADIUS: usize = 1;
const DEFAULT_THUMBNAIL_SIZE: f32 = 300.0;

impl Default for Settings {
    fn default() -> Self {
        Self {
            open: false,
            tab: SettingsTab::General,
            prefetch_radius: DEFAULT_PREFETCH_RADIUS,
            unload_offscreen_thumbs: true,
            thumbnail_size: DEFAULT_THUMBNAIL_SIZE,
            hd_thumbnails: false,
            confirm_before_delete: true,
            live_file_updates: false,
            advanced_tools: false,
            similar_model: crate::similar::Pick::default(),
            similar_downloads: crate::similar::Downloads::default(),
            save_place: Default::default(),
            enable_extended_formats: false,
            last_ai_model: "Select AI...".to_string(),
            tag_manager: Default::default(),
            ai_chat: false,
            ai_voice_style: crate::voice::DEFAULT_STYLE.to_string(),
            ai_auto_speak: false,
            ai_detailed_vision: false,
            ai_krea_prompts: false,
            ai_assistant: false,
            ai_assistant_swap: true,
            ai_assistant_model: None,
            gen_uses: std::collections::BTreeMap::new(),
            ai_memory_enabled: false,
            ai_tag_images: false,
            ai_web_research: false,
            ai_gemma_model: crate::llm::GemmaModel::default(),
            ai_image_detail: crate::llm::ImageDetail::default(),
            ai_gen: crate::llm::GenParams::default(),
            ai_voice_ref_audio: String::new(),
            ai_voice_ref_text: String::new(),
            theme: Theme::default(),
            layout: Layout::default(),
            // A deep navy reads well behind the glass panels by default.
            glass_bg: [20, 22, 34],
            glass_backdrop: Backdrop::default(),
            glass_light: false,
            liquid_backdrop: Backdrop::Flow,
            liquid_glass: false,
            glass_black_hole: false,
            liquid_black_hole: false,
            ai_chat_text_enabled: false,
            // A dark ink — the useful pick for the "light text on a light
            // theme" case that motivates this setting.
            ai_chat_text: [35, 37, 42],
            ai_chat_icon_enabled: false,
            ai_chat_icon: [35, 37, 42],
            ai_orb_color_enabled: false,
            // The orb's classic light blue (its dark-theme accent).
            ai_orb_color: [64, 140, 255],
            input_folder: String::new(),
            output_folder: String::new(),
            ftp_enabled: false,
            ftp_host: String::new(),
            ftp_port: 21,
            ftp_user: String::new(),
            ftp_secure: false,
            loop_video: false,
            video_thumbnail_play: false,
            show_stats: true,
            movable_popups: true,
            media_filter: MediaFilter::default(),
            dismissed_app_version: String::new(),
            dismissed_comfy_version: String::new(),
            ui_scale: 1.0,
            ui_scale_auto: true,
            link: crate::link::LinkSettings::default(),
            train: crate::train::TrainSettings::default(),
        }
    }
}

/// Render the settings window when it's open. Mutates `settings` in place; the
/// title-bar close button dismisses it (so does clicking the gear again).
/// `ftp` carries the FTP/FTPS tab's live state (password + connection test);
/// `llm` the AI Model tab's (setup download + inference worker); `link` the
/// Link tab's (the running host or receiver); `train` the AI Training tab's
/// (Krea 2 LoRA trainer, Link VRAM router, and live preview state).
#[allow(clippy::too_many_arguments)]
pub fn show(
    ctx: &egui::Context,
    settings: &mut Settings,
    update: &mut crate::update::UpdateState,
    ftp: &mut crate::ftp::FtpState,
    llm: &mut crate::llm::LlmState,
    link: &mut crate::link::LinkState,
    train: &mut crate::train::TrainState,
    current_folder: Option<&std::path::Path>,
) {
    if !settings.open {
        return;
    }

    // (Escape closes AI Training's comparison window first, when that is up.)
    let mut want_close = ctx.input(|i| i.key_pressed(egui::Key::Escape))
        && !egui::Popup::is_any_open(ctx)
        && !ctx.egui_wants_keyboard_input()
        && !train.comparing();
    // One fixed window size for every tab (clamped only to the screen so it
    // still fits small displays) — the size never follows a tab's content.
    let (win_w, win_h) = settings_window_size(ctx.content_rect());
    let mut go_back = false;
    // The sections, cards and rows the tabs draw (here, in Link and in
    // Updates) take the Find Issues look while this window is drawn.
    FRESH.set(true);
    MAIN.set(true);
    egui::Window::new("Settings")
        .id(egui::Id::new("settings_window"))
        .title_bar(false) // custom header inside (matches the other popups)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .frame(fresh_window_frame())
        .fixed_size(egui::vec2(win_w, win_h))
        .show(ctx, |ui| {
            // Pill-ish inputs everywhere (text fields, buttons, combos) — the
            // rounded-10 look the FTP Server fields established, applied
            // window-wide so every tab's boxes match.
            let radius = egui::CornerRadius::same(10);
            let visuals = ui.visuals_mut();
            visuals.widgets.noninteractive.corner_radius = radius;
            visuals.widgets.inactive.corner_radius = radius;
            visuals.widgets.hovered.corner_radius = radius;
            visuals.widgets.active.corner_radius = radius;
            visuals.widgets.open.corner_radius = radius;

            // Two columns: a left sidebar (gear + "Settings" title over a
            // vertical tab list) and the active tab's header + body on the
            // right. A hairline divider between them spans the window's full
            // height.
            let row = ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;

                // --- Sidebar ---
                ui.vertical(|ui| {
                    ui.set_width(SIDEBAR_W);
                    // The title as Find Issues has it: bold, a muted icon
                    // beside it.
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        ui.add(
                            egui::Image::new(egui::include_image!("../icons/settings.svg"))
                                .fit_to_exact_size(egui::vec2(17.0, 17.0))
                                .tint(crate::theme::icon_tint(MUTED())),
                        );
                        ui.label(egui::RichText::new("Settings").color(TEXT()).font(bold(19.0)));
                    });
                    ui.add_space(10.0);
                    // The underline beneath the title (as in the design sketch).
                    let w = ui.available_width() - 10.0;
                    let (line, _) = ui.allocate_exact_size(egui::vec2(w, 1.0), egui::Sense::hover());
                    ui.painter().hline(line.x_range(), line.center().y, egui::Stroke::new(1.0_f32, hairline()));
                    ui.add_space(12.0);

                    ui.spacing_mut().item_spacing.y = 4.0;
                    let update_waiting = update.badge(settings);
                    tab_button(
                        ui,
                        settings,
                        SettingsTab::General,
                        "General",
                        // (Advanced settings are on it, and there the app's
                        // files move.)
                        crate::save_place::tab_dot(),
                    );
                    tab_button(
                        ui,
                        settings,
                        SettingsTab::Appearance,
                        "Appearance",
                        TabDot::None,
                    );
                    tab_button(
                        ui,
                        settings,
                        SettingsTab::AiModel,
                        "AI Model",
                        TabDot::None,
                    );
                    tab_button(
                        ui,
                        settings,
                        SettingsTab::AiTraining,
                        "AI Training",
                        train.tab_dot(),
                    );
                    tab_button(
                        ui,
                        settings,
                        SettingsTab::Link,
                        "Link",
                        TabDot::None,
                    );
                    tab_button(
                        ui,
                        settings,
                        SettingsTab::Ftp,
                        "FTP / FTPS",
                        TabDot::None,
                    );
                    tab_button(
                        ui,
                        settings,
                        SettingsTab::Updates,
                        "Updates",
                        if update_waiting { TabDot::Alert } else { TabDot::None },
                    );
                });
                ui.add_space(SIDEBAR_GAP);

                // --- Content ---
                ui.vertical(|ui| {
                    let (title, subtitle) = match settings.tab {
                        SettingsTab::General => ("General", "Workspace behaviour, thumbnails, video playback, and file safety."),
                        SettingsTab::Advanced => ("Advanced settings", "Extra tools for videos and images, and where your files are saved."),
                        SettingsTab::Appearance => ("Appearance", "Layout mode, interface scale, colour themes, and chat readability."),
                        SettingsTab::AiModel => ("AI Model", "Local chat & vision models, work assistant, and neural voice."),
                        SettingsTab::AiTraining => ("AI Training", "Train Krea 2 LoRAs with live quality previews and Link auto-VRAM."),
                        SettingsTab::Link => ("Link", "Share models, GPU power, and files across PCs on your local network."),
                        SettingsTab::Ftp => ("FTP / FTPS", "Browse and tag image libraries hosted on a remote FTP server."),
                        SettingsTab::Updates => ("Updates", "Check for Clarity TagFlow releases and update ComfyUI in place."),
                    };
                    let back = (settings.tab == SettingsTab::Advanced).then_some("Back to General");
                    match tab_header_with(ui, title, subtitle, back) {
                        Some(HeaderClick::Close) => want_close = true,
                        Some(HeaderClick::Back) => go_back = true,
                        None => {}
                    }

                    // The body fills the window's fixed height exactly (no
                    // shrinking to content) and scrolls when a tab is taller;
                    // the sidebar and tab header stay pinned.
                    // Push the scrollbar out to the window's edge instead of
                    // sitting on the controls.
                    let mut scroll_ui = window_edge_scroll_ui(ui);
                    egui::ScrollArea::vertical()
                        // The Advanced page scrolls on its own, so Back is to
                        // where General was left.
                        .id_salt(("settings_body", settings.tab == SettingsTab::Advanced))
                        .auto_shrink([false, false])
                        .show(&mut scroll_ui, |ui| {
                            ui.set_width((ui.available_width() - SCROLL_GUTTER).max(0.0));
                            // Scope widget ids by tab: switches at the same
                            // layout position in two tabs would otherwise share
                            // an auto-id, and the animation state left behind by
                            // one tab's toggle plays back on the other's.
                            ui.push_id(settings.tab, |ui| match settings.tab {
                                SettingsTab::General => general_tab(ui, settings),
                                SettingsTab::Advanced => advanced_tab(ui, settings),
                                SettingsTab::Appearance => appearance_tab(ui, settings),
                                SettingsTab::AiModel => ai_model_tab(ui, settings, llm),
                                SettingsTab::AiTraining => crate::train::settings_tab(ui, settings, train, current_folder),
                                SettingsTab::Link => crate::link::settings_tab(ui, settings, link),
                                SettingsTab::Ftp => ftp_tab(ui, settings, ftp),
                                SettingsTab::Updates => crate::update::updates_tab(ui, update, settings),
                            });
                        });
                    crate::edge_scroll_done(ui, &scroll_ui, SCROLL_GUTTER);
                });
            });

            // The sidebar/content divider, full height like the sketch.
            let rect = row.response.rect;
            ui.painter().vline(
                rect.left() + SIDEBAR_DIVIDER_X,
                rect.y_range(),
                egui::Stroke::new(1.0_f32, hairline()),
            );
        });
    FRESH.set(false);
    MAIN.set(false);

    // From the next frame on: General under this page's header, which is
    // shorter than its own, would lose its place.
    if go_back {
        settings.tab = SettingsTab::General;
    }
    settings.open = !want_close;
}

/// The General tab: workspace, viewer/browser, video, files/safety, and about.
fn general_tab(ui: &mut egui::Ui, settings: &mut Settings) {
    section(ui, "Workspace", |ui| {
        toggle_row(
            ui,
            "Show CPU / RAM stats",
            Some("Live hardware meters in the top bar. Off is cleaner and skips polling."),
            &mut settings.show_stats,
        );
        row_sep(ui);
        toggle_row(
            ui,
            "Movable popups",
            Some("Drag floating popups around and remember where you leave them."),
            &mut settings.movable_popups,
        );
    });

    section(ui, "Viewer & Browser", |ui| {
        row(
            ui,
            "Prefetch radius",
            Some("Images decoded ahead and behind the current one for smoother paging."),
            |ui| {
                ui.spacing_mut().slider_width = 128.0;
                ui.add(
                    PillSlider::new(&mut settings.prefetch_radius, 0..=3)
                        .default_value(DEFAULT_PREFETCH_RADIUS as f64),
                );
            },
        );
        row_sep(ui);
        row(
            ui,
            "Thumbnail size",
            Some("Maximum height a thumbnail tile can take in the browser list."),
            |ui| {
                ui.spacing_mut().slider_width = 112.0;
                ui.add(
                    PillSlider::new(&mut settings.thumbnail_size, 120.0..=400.0)
                        .step_by(10.0)
                        .suffix(" px")
                        .default_value(DEFAULT_THUMBNAIL_SIZE as f64),
                );
            },
        );
        row_sep(ui);
        toggle_row(
            ui,
            "HD thumbnails",
            Some("Decode crisper thumbnail tiles (uses more memory and CPU)."),
            &mut settings.hd_thumbnails,
        );
        row_sep(ui);
        toggle_row(
            ui,
            "Unload off-screen thumbnails",
            Some("Free scrolled-away textures to save memory; tiles re-decode on scroll-back."),
            &mut settings.unload_offscreen_thumbs,
        );
    });

    section(ui, "Video playback", |ui| {
        toggle_row(
            ui,
            "Loop videos",
            Some("Restart playback from the beginning when a clip reaches the end."),
            &mut settings.loop_video,
        );
        row_sep(ui);
        toggle_row(
            ui,
            "Video thumbnail previews",
            Some("Play muted looping previews on visible video tiles. Uses more CPU."),
            &mut settings.video_thumbnail_play,
        );
    });

    section(ui, "Files & Safety", |ui| {
        toggle_row(
            ui,
            "Confirm before deleting",
            Some("Ask before deleting an image and its .txt sidecar."),
            &mut settings.confirm_before_delete,
        );
        row_sep(ui);
        toggle_row(
            ui,
            "Live file updates",
            Some("Watch the open folder so newly saved images appear automatically."),
            &mut settings.live_file_updates,
        );

        // Only shown in builds that actually compiled in a decoder for the
        // extended formats (the `avif` cargo feature). Without it the
        // toggle would do nothing useful, so it's hidden entirely.
        #[cfg(feature = "avif")]
        {
            row_sep(ui);
            toggle_row(
                ui,
                "Extended formats",
                Some("Enable AVIF, HEIC, and camera RAW (.dng, .arw, .cr2, .nef) decoders."),
                &mut settings.enable_extended_formats,
            );
        }
        row_sep(ui);
        row(
            ui,
            "Adult-content confirmation",
            Some("One-time 18+ notice for adult-capable downloaders. Reset on shared PCs."),
            |ui| {
                if crate::age_gate::acknowledged() {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        if button(ui, "Reset").clicked() {
                            crate::age_gate::reset();
                        }
                        status_pill(ui, "Confirmed", egui::Color32::from_rgb(46, 160, 67));
                    });
                } else {
                    status_pill(ui, "Not confirmed", MUTED());
                }
            },
        );
    });

    // On its own under Files & Safety: it opens a page instead of holding a
    // switch.
    card(ui, |ui| {
        let state = if settings.advanced_tools { "On" } else { "Off" };
        let about = crate::save_place::note().unwrap_or("Extra tools, and where your files are saved.");
        if nav_row(ui, "Advanced settings", about, state).clicked() {
            settings.tab = SettingsTab::Advanced;
        }
    });

    section(ui, "About", |ui| {
        row(
            ui,
            "Clarity TagFlow",
            Some("Native image viewer, tagger, and local AI toolbox (MIT License)."),
            |ui| {
                status_pill(ui, concat!("v", env!("CARGO_PKG_VERSION")), MUTED());
            },
        );
    });
}

/// General's Advanced settings page: the switch, and what it turns on.
fn advanced_tab(ui: &mut egui::Ui, settings: &mut Settings) {
    ui.add_space(4.0);
    card(ui, |ui| {
        toggle_row(
            ui,
            "Advanced settings",
            Some("Adds the tools below. Turn it off and they're gone again."),
            &mut settings.advanced_tools,
        );
    });
    let on = settings.advanced_tools;
    section(ui, "What you get", |ui| {
        let ffmpeg = match crate::frames::tool_mb() {
            Some(mb) => format!("Downloads ffmpeg the first time ({mb} MB), unless you have it."),
            None => "Needs ffmpeg installed.".to_string(),
        };
        feature_row(
            ui,
            egui::include_image!("../icons/video.svg"),
            "Turn videos into images",
            &format!(
                "Find Issues gets a Video frames tab. It saves every frame of a video, or of every video in a \
                 folder, as JPG or PNG. {ffmpeg}"
            ),
            on,
        );
        row_sep(ui);
        let model = match settings.similar_downloads.missing_mb(settings.similar_model) {
            0 => String::new(),
            mb => format!(" Downloads what it needs the first time ({mb} MB)."),
        };
        feature_row(
            ui,
            egui::include_image!("../icons/image_search.svg"),
            "Find similar images",
            &format!(
                "The image on show gets a button in its bottom left corner, in the viewer and in the gallery. It finds \
                 the images in the folder that look most like it.{model}"
            ),
            on,
        );
        row_sep(ui);
        feature_row(
            ui,
            egui::include_image!("../icons/info.svg"),
            "See how an image was made",
            "In Text to Image, the picture on show gets an info button in its bottom right corner. It shows the \
             prompt, model and settings over the picture, with a button to remake it.",
            on,
        );
    });
    crate::save_place::view::show(ui, &mut settings.save_place, on);
    ui.add_enabled_ui(on, |ui| {
        section(ui, "Model for similar images", |ui| {
            for (i, pick) in similar::Pick::ALL.into_iter().enumerate() {
                if i > 0 {
                    row_sep(ui);
                }
                similar_model_row(ui, settings, pick);
            }
        });
    });
}

/// A model that finds similar images, or the two together: what it's like, and
/// the button to download it or to use it.
fn similar_model_row(ui: &mut egui::Ui, settings: &mut Settings, pick: similar::Pick) {
    let about = match pick {
        similar::Pick::Clip => "Goes by what's in a picture, like a beach or a street.",
        similar::Pick::DinoV2 => {
            "Goes by how a picture looks. Pickier, and better at close matches and cropped copies. Takes 2–3× as long the \
             first time in a folder."
        }
        similar::Pick::Both => {
            "CLIP and DINOv2 together, for slightly better matches. Takes 3–4× as long as CLIP the first time in a folder."
        }
    };
    let have = settings.similar_downloads.have(pick);
    let missing = settings.similar_downloads.missing_mb(pick);
    // (One of the two is here already.)
    let size = if (1..pick.mb()).contains(&missing) { format!("{missing} MB more") } else { format!("{} MB", pick.mb()) };
    let mut sub = format!("{size} · {about}");
    if let Have::Failed(why) = &have {
        sub += &format!(" Couldn't download it: {why}");
    }
    row_with(ui, pick.name(), Some(&sub), 118.0, |ui| match have {
        Have::Getting(pct) => {
            status_pill(ui, &format!("{pct}%"), crate::theme::ACCENT1());
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(150));
        }
        Have::Here if settings.similar_model == pick => status_pill(ui, "Active", egui::Color32::from_rgb(46, 160, 67)),
        Have::Here => {
            if button(ui, "Use").clicked() {
                settings.similar_model = pick;
            }
        }
        Have::No | Have::Failed(_) => {
            if button(ui, "Download").clicked() {
                // The first one here is the one to use.
                let in_use = settings.similar_downloads.have(settings.similar_model);
                if !matches!(in_use, Have::Here | Have::Getting(_)) {
                    settings.similar_model = pick;
                }
                settings.similar_downloads.start(pick);
            }
        }
    });
}

/// One thing a switch turns on: its icon, lit while it's `on`, beside its name
/// and what it does.
fn feature_row(ui: &mut egui::Ui, icon: egui::ImageSource<'_>, label: &str, about: &str, on: bool) {
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        let (rect, _) = ui.allocate_exact_size(egui::vec2(34.0, 34.0), egui::Sense::hover());
        let (fill, ink) = if on {
            (crate::theme::selection_outline(), egui::Color32::WHITE)
        } else {
            (TEXT().gamma_multiply(0.07), crate::theme::icon_tint(MUTED()))
        };
        ui.painter().rect_filled(rect, 10.0, fill);
        let at = egui::Rect::from_center_size(rect.center(), egui::vec2(19.0, 19.0));
        egui::Image::new(icon).tint(ink).paint_at(ui, at);
        ui.vertical(|ui| {
            ui.label(egui::RichText::new(label).color(TEXT()).font(bold(13.5)));
            ui.add_space(3.0);
            ui.label(egui::RichText::new(about).color(MUTED()).size(12.0));
        });
    });
}

/// The Appearance tab: layout, interface scaling, theme, glass backdrop, and
/// AI chat colour overrides. Changing a theme updates `settings.theme` live.
fn appearance_tab(ui: &mut egui::Ui, settings: &mut Settings) {
    section(ui, "Theme & Layout", |ui| {
        row(
            ui,
            "Layout",
            Some("Panels shows browser, viewer & tags; Gallery fills the window with a grid."),
            |ui| {
                layout_dropdown(
                    ui,
                    "layout",
                    &mut settings.layout,
                    &[
                        (Layout::Panels, LayoutIcon::Panels, "Panels", "Browser, viewer & tags"),
                        (Layout::Gallery, LayoutIcon::Gallery, "Gallery", "Full-window image grid"),
                    ],
                );
            },
        );
        row_sep(ui);
        row(
            ui,
            "Interface size",
            Some("Scale text, icons, and panels. Auto matches your monitor's resolution."),
            |ui| {
                let pct = |v: f32| format!("{}%", (v * 100.0).round() as i32);
                // `None` is Auto. A size from before the steps (not one of
                // them) stays listed, so the pill shows it.
                let mut choice = if settings.ui_scale_auto {
                    None
                } else {
                    let step = UI_SCALE_STEPS.into_iter().find(|s| (settings.ui_scale - s).abs() < 0.001);
                    Some(step.unwrap_or(settings.ui_scale))
                };
                let auto = format!("Auto ({})", pct(auto_ui_scale(ui.ctx())));
                let mut sizes: Vec<f32> = UI_SCALE_STEPS.to_vec();
                if let Some(v) = choice.filter(|v| !UI_SCALE_STEPS.contains(v)) {
                    sizes.push(v);
                    sizes.sort_by(f32::total_cmp);
                }
                let labels: Vec<String> = sizes.iter().map(|&v| pct(v)).collect();
                let mut options = vec![(None, auto.as_str(), None, None)];
                options.extend(sizes.iter().zip(&labels).map(|(&v, l)| (Some(v), l.as_str(), None, None)));
                if pill_dropdown(ui, "ui_scale", &mut choice, &options) {
                    match choice {
                        None => settings.ui_scale_auto = true,
                        Some(v) => {
                            settings.ui_scale_auto = false;
                            settings.ui_scale = v;
                        }
                    }
                }
            },
        );
        row_sep(ui);
        row(
            ui,
            "Colour theme",
            Some("Applies instantly. Space & Aurora animate; Glass & Liquid Glass are translucent."),
            |ui| {
                // Each theme's dot: its surface, or the colour it's known by.
                let dot = |r, g, b| Some(egui::Color32::from_rgb(r, g, b));
                pill_dropdown(
                    ui,
                    "theme",
                    &mut settings.theme,
                    &[
                        (Theme::Dark, "Dark", dot(40, 40, 43), None),
                        (Theme::Light, "Light", dot(240, 241, 244), None),
                        (Theme::Space, "Space", dot(38, 36, 92), None),
                        (Theme::Aurora, "Aurora", dot(235, 130, 175), None),
                        (Theme::Glass, "Glass", dot(110, 150, 200), None),
                        (Theme::LiquidGlass, "Liquid Glass", dot(150, 120, 255), None),
                    ],
                );
            },
        );
    });

    // Glass-only controls sit immediately under Theme & Layout so selecting
    // Glass or Liquid Glass reveals its backdrop options right in view.
    let liquid = settings.theme == Theme::LiquidGlass;
    if settings.theme == Theme::Glass || liquid {
        section(ui, if liquid { "Liquid Glass" } else { "Glass" }, |ui| {
            row(
                ui,
                "Panels",
                Some(if liquid {
                    "Dark or light frosted glass — both blur and bend what's behind them."
                } else {
                    "Dark is classic tinted glass; Light is frosted white."
                }),
                |ui| {
                    pill_dropdown(
                        ui,
                        "glass_light",
                        &mut settings.glass_light,
                        &[(false, "Dark", None, None), (true, "Light", None, None)],
                    );
                },
            );
            row_sep(ui);
            row(
                ui,
                "Background colour",
                Some("Base colour showing through translucent panels and gutters."),
                |ui| {
                    color_pill(ui, &mut settings.glass_bg);
                },
            );
            row_sep(ui);
            row(
                ui,
                "Backdrop",
                Some(match settings.backdrop() {
                    Backdrop::BlackHole => "Stands still while images are made or a LoRA trains.",
                    _ if liquid => "Animated scene refracted behind the Liquid Glass surfaces.",
                    _ => "Optional animated layer over the background colour.",
                }),
                |ui| {
                    let options = [
                        (Backdrop::Solid, "Solid", None, None),
                        (Backdrop::Starfield, "Starfield", None, None),
                        (Backdrop::Aurora, "Aurora glow", None, None),
                        (Backdrop::BlackHole, "Black hole", None, None),
                        (Backdrop::Flow, "Flowing colours", None, None),
                    ];
                    if liquid {
                        pill_dropdown(ui, "liquid_backdrop", &mut settings.liquid_backdrop, &options);
                    } else {
                        // Not flowing colours: Glass's pick is saved where
                        // older builds read it (see `liquid_backdrop`).
                        pill_dropdown(ui, "glass_backdrop", &mut settings.glass_backdrop, &options[..4]);
                    }
                },
            );
        });
    }

    // AI chat: optional custom colours for the chat's text, its icons, and the
    // AI orb — for theme combinations where the defaults are hard to read
    // (e.g. Aurora's bright pastel glow). Picking a colour activates the
    // override; Reset returns to the theme's own colour. Applied live —
    // pushed into the theme each frame from main.rs.
    section(ui, "AI chat colours", |ui| {
        row(
            ui,
            "Text colour",
            Some("Override message text colour for better contrast on bright themes."),
            |ui| {
                let theme_col = crate::theme::chat_aurora_ink().unwrap_or(TEXT());
                override_pill(ui, &mut settings.ai_chat_text_enabled, &mut settings.ai_chat_text, theme_col);
            },
        );
        row_sep(ui);
        row(
            ui,
            "Icon colour",
            Some("Conversation action icons only — the composer keeps the theme's tint."),
            |ui| {
                let theme_col = crate::theme::chat_aurora_ink().unwrap_or(crate::theme::icon_tint(TEXT()));
                override_pill(ui, &mut settings.ai_chat_icon_enabled, &mut settings.ai_chat_icon, theme_col);
            },
        );
        row_sep(ui);
        row(
            ui,
            "Orb colour",
            Some("Accent colour for the glowing AI orb in the chat and top bar."),
            |ui| {
                override_pill(
                    ui,
                    &mut settings.ai_orb_color_enabled,
                    &mut settings.ai_orb_color,
                    crate::theme::orb_color(),
                );
            },
        );
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelFilter {
    All,
    Vision,
    TextOnly,
}

/// Clickable disclosure header inside a card: bold title + quiet subtitle on
/// the left, animated chevron on the right. Toggles `open` on click.
fn disclosure_header(
    ui: &mut egui::Ui,
    id_salt: &str,
    title: &str,
    sub: &str,
    badge: Option<(&str, egui::Color32)>,
    open: &mut bool,
) {
    let id = ui.id().with(("disclosure", id_salt));
    let avail = ui.available_width();
    let h = 42.0;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(avail, h), egui::Sense::click());
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    if resp.clicked() {
        *open = !*open;
    }
    let t = ui.ctx().animate_bool_with_time(id.with("t"), *open, 0.16);
    if ui.is_rect_visible(rect) {
        let title_w = {
            let p = ui.painter();
            if resp.hovered() {
                let hover_rect = rect.expand2(egui::vec2(6.0, 2.0));
                p.rect_filled(hover_rect, 10.0, well_fill());
            }
            let title_pos = egui::pos2(rect.left(), rect.top() + 3.0);
            let title_galley = p.layout_no_wrap(title.to_string(), bold(13.5), TEXT());
            let title_w = title_galley.size().x;
            p.galley(title_pos, title_galley, TEXT());

            let sub_pos = egui::pos2(rect.left(), rect.top() + 22.0);
            let sub_w = (avail - 34.0).max(40.0);
            let sub_galley = p.layout(sub.to_string(), egui::FontId::proportional(12.0), MUTED(), sub_w);
            p.galley(sub_pos, sub_galley, MUTED());

            let chev_c = egui::pos2(rect.right() - 10.0, rect.center().y);
            paint_chevron(p, chev_c, t, if resp.hovered() { TEXT() } else { MUTED() });
            title_w
        };

        if let Some((b_label, b_color)) = badge {
            let pill_rect = egui::Rect::from_min_size(
                egui::pos2(rect.left() + title_w + 8.0, rect.top() + 2.0),
                egui::vec2(88.0, 20.0),
            );
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(pill_rect));
            status_pill(&mut child, b_label, b_color);
        }
    }
}

/// One of the two calm starter tiles shown when no local model is installed yet.
#[allow(clippy::too_many_arguments)]
fn starter_model_tile(
    ui: &mut egui::Ui,
    tier: &str,
    badge: Option<&str>,
    model: crate::llm::GemmaModel,
    blurb: &str,
    primary: bool,
    busy: bool,
    enabled: bool,
) -> bool {
    let mut clicked = false;
    egui::Frame::new()
        .fill(well_fill())
        .stroke(egui::Stroke::new(1.0_f32, hairline()))
        .corner_radius(egui::CornerRadius::same(12))
        .inner_margin(egui::Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 2.0);
                ui.label(egui::RichText::new(tier).color(TEXT()).font(bold(13.5)));
                if let Some(b) = badge {
                    status_pill(ui, b, crate::theme::ACCENT1());
                }
            });
            ui.add_space(3.0);
            ui.label(
                egui::RichText::new(format!("{} · {}", model.label(), model.size_label()))
                    .color(MUTED())
                    .font(bold(12.0)),
            );
            ui.add_space(6.0);
            ui.label(egui::RichText::new(blurb).color(MUTED()).size(12.0));
            ui.add_space(12.0);
            ui.add_enabled_ui(enabled && !busy, |ui| {
                let label = if busy { "Downloading…" } else { "Download" };
                let resp = if primary { accent_button(ui, label) } else { button(ui, label) };
                if resp.clicked() {
                    clicked = true;
                }
            });
        });
    clicked
}

/// The AI Model tab: starts with a calm two-choice download when empty,
/// condenses into a single Active model card once ready, and keeps the full
/// 7-model library and OmniVoice details tucked behind quiet disclosures.
fn ai_model_tab(ui: &mut egui::Ui, settings: &mut Settings, llm: &mut crate::llm::LlmState) {
    use crate::llm::GemmaModel;
    const GREEN: egui::Color32 = egui::Color32::from_rgb(46, 160, 67);
    llm.poll(ui.ctx());

    // Linked to a host that runs the chat (Settings → Link).
    if let Some((_, host)) = crate::link::remote_chat() {
        section(ui, "Linked host", |ui| {
            let model = crate::link::remote_chat_model().unwrap_or_else(|| "its model".to_string());
            row(
                ui,
                &format!("Running on {host}"),
                Some(&format!(
                    "Using {model} via Settings → Link. Traffic is encrypted and nothing is stored there."
                )),
                |ui| {
                    status_pill(ui, "Linked", GREEN);
                },
            );
        });
    }

    let installed_models: Vec<GemmaModel> = GemmaModel::ALL.into_iter().filter(|m| m.installed()).collect();
    let downloading_model = llm.download.as_ref().map(|_| llm.download_model.unwrap_or(llm.model));
    let lib_open_id = ui.id().with("ai_model_library_open");
    let mut lib_open = ui.data(|d| d.get_temp::<bool>(lib_open_id)).unwrap_or(false);

    // Active download card right at the top so progress is always calm and clear.
    if let Some(dl) = &llm.download {
        let dl_model = llm.download_model.unwrap_or(llm.model);
        let pct = dl.pct();
        section(ui, "Downloading model", |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(dl_model.label()).color(TEXT()).font(bold(14.0)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(format!("{pct}%")).color(crate::theme::ACCENT1()).font(bold(13.0)));
                });
            });
            ui.add_space(8.0);
            ui.add(
                egui::ProgressBar::new(pct as f32 / 100.0)
                    .desired_height(8.0)
                    .corner_radius(egui::CornerRadius::same(4)),
            );
            ui.add_space(6.0);
            hint(ui, "Saving locally — you can keep using Clarity TagFlow while this finishes.");
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(150));
        });
    }

    // --- Hero card: simple 2-choice starter when empty, calm Active model card when ready. ---
    if installed_models.is_empty() {
        section(ui, "Get started", |ui| {
            hint(ui, "Runs privately on your PC — no account or cloud. Pick a starter model to download:");
            ui.add_space(10.0);

            let busy = llm.download.is_some();
            let can_dl = crate::llm::BUILT_WITH_LLM;
            let mut pick: Option<GemmaModel> = None;

            ui.columns(2, |cols| {
                cols[0].set_width(cols[0].available_width());
                if starter_model_tile(
                    &mut cols[0],
                    "Light & Fast",
                    None,
                    GemmaModel::E4B,
                    "Quick answers & sees images. Fits 8 GB+ GPUs.",
                    true,
                    busy,
                    can_dl,
                ) {
                    pick = Some(GemmaModel::E4B);
                }
                cols[1].set_width(cols[1].available_width());
                if starter_model_tile(
                    &mut cols[1],
                    "Best Quality",
                    Some("Recommended"),
                    GemmaModel::D31B,
                    "Strongest reasoning & vision. Best for 16 GB+ GPUs.",
                    false,
                    busy,
                    can_dl,
                ) {
                    pick = Some(GemmaModel::D31B);
                }
            });

            if let Some(m) = pick {
                settings.ai_gemma_model = m;
                llm.set_model(m);
                llm.start_download(m);
            }

            if !crate::llm::BUILT_WITH_LLM {
                ui.add_space(10.0);
                ui.label(
                    egui::RichText::new("This build was compiled without the AI feature (`llm`).")
                        .color(egui::Color32::from_rgb(210, 70, 70))
                        .size(12.0),
                );
            }
            if let Some(e) = &llm.download_err {
                ui.add_space(8.0);
                ui.label(egui::RichText::new(e).color(egui::Color32::from_rgb(210, 70, 70)).size(12.0));
            }
        });
    } else {
        section(ui, "Active model", |ui| {
            let active = settings.ai_gemma_model;
            let active_ready = active.installed();
            let engine = if crate::llm::BUILT_WITH_GPU { "GPU (Vulkan)" } else { "CPU" };
            let cap = if active.sees_images() { "Text & Vision" } else { "Text only" };
            let summary = if crate::llm::BUILT_WITH_LLM {
                format!("{} · {} · {}", active.size_label(), cap, engine)
            } else {
                format!("{} · {}", active.size_label(), cap)
            };

            ui.horizontal(|ui| {
                let ctrl_w = if installed_models.len() > 1 { ROW_CONTROL_W } else { 126.0 };
                let text_w = (ui.available_width() - ctrl_w).max(0.0);
                ui.vertical(|ui| {
                    ui.set_width(text_w);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(8.0, 2.0);
                        ui.label(egui::RichText::new(active.label()).color(TEXT()).font(bold(14.0)));
                        if active_ready && crate::llm::BUILT_WITH_LLM {
                            status_pill(ui, "Ready", GREEN);
                        } else if !active_ready {
                            status_pill(ui, "Not downloaded", MUTED());
                        }
                    });
                    ui.add_space(3.0);
                    ui.label(egui::RichText::new(summary).color(MUTED()).size(12.0));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if !active_ready && crate::llm::BUILT_WITH_LLM && llm.download.is_none() {
                        if accent_button(ui, "Download").clicked() {
                            llm.start_download(active);
                        }
                    } else if installed_models.len() > 1 {
                        let options: Vec<_> = installed_models
                            .iter()
                            .map(|&m| (m, m.label(), Some(GREEN), Some(m.size_label())))
                            .collect();
                        let mut chosen = if active_ready { active } else { installed_models[0] };
                        if pill_dropdown(ui, "ai_active_model", &mut chosen, &options) {
                            settings.ai_gemma_model = chosen;
                            llm.set_model(chosen);
                        }
                    } else if button(ui, if lib_open { "Hide models" } else { "More models" }).clicked() {
                        lib_open = !lib_open;
                    }
                });
            });

            if !crate::llm::BUILT_WITH_LLM {
                ui.add_space(8.0);
                ui.label(
                    egui::RichText::new("This build was compiled without the AI feature (`llm`).")
                        .color(egui::Color32::from_rgb(210, 70, 70))
                        .size(12.0),
                );
            } else if !crate::llm::BUILT_WITH_GPU {
                ui.add_space(6.0);
                hint(ui, "For GPU acceleration, run the build made by scripts\\build-vulkan.cmd.");
            }

            if let Some(e) = &llm.download_err {
                ui.add_space(6.0);
                ui.label(egui::RichText::new(e).color(egui::Color32::from_rgb(210, 70, 70)).size(12.0));
            }

            // Image detail — Gemma 4 only, tucked neatly inside the Active model card.
            if crate::llm::BUILT_WITH_LLM && active_ready && active.has_image_detail() {
                row_sep(ui);
                row(
                    ui,
                    "Image detail",
                    Some("Higher detail reads small text & faces using more VRAM. Auto-lowers if needed."),
                    |ui| {
                        let levels = crate::llm::ImageDetail::ALL;
                        let notes: Vec<String> = levels.iter().map(|l| format!("{} tokens", l.tokens())).collect();
                        let options: Vec<_> =
                            levels.iter().zip(&notes).map(|(&l, note)| (l, l.label(), None, Some(note.as_str()))).collect();
                        let mut level = settings.ai_image_detail;
                        if pill_dropdown(ui, "ai_image_detail", &mut level, &options) {
                            settings.ai_image_detail = level;
                            llm.set_image_detail(level);
                        }
                    },
                );
                if let Some(reason) = &llm.detail_reason {
                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new(reason)
                            .color(egui::Color32::from_rgb(214, 150, 40))
                            .size(12.0),
                    );
                }
            }
        });
    }

    // --- AI modes: clean switches only ---
    if llm.usable() {
        section(ui, "AI modes", |ui| {
            switch_row(
                ui,
                "Activate AI Chat",
                Some("Swap the main view for a full-window chat. Switching off frees memory."),
                |ui| {
                    if switch(ui, &mut settings.ai_chat).changed() {
                        if settings.ai_chat {
                            llm.cancel_unload();
                        } else {
                            llm.chat_off(settings.ai_assistant);
                        }
                    }
                },
            );
            row_sep(ui);
            switch_row(
                ui,
                "Work assistant",
                Some("Add a compact AI companion in the top bar that can inspect views and generate."),
                |ui| {
                    if switch(ui, &mut settings.ai_assistant).changed() {
                        if settings.ai_assistant {
                            llm.cancel_unload();
                        } else if !settings.ai_chat {
                            llm.unload();
                        }
                    }
                },
            );
            if crate::link::runs_here() {
                row_sep(ui);
                toggle_row(
                    ui,
                    "Take turns on the graphics card",
                    Some("Unload the chat model while generating images and vice versa. Off if VRAM fits both."),
                    &mut settings.ai_assistant_swap,
                );
            }
        });
    }

    // --- Model library: collapsed by default so the tab stays calm & easy on the eyes ---
    if crate::llm::BUILT_WITH_LLM {
        let total = GemmaModel::ALL.len();
        let lib_sub = if installed_models.is_empty() {
            format!("Browse all {total} local models (Gemma, Qwen, DeepSeek)")
        } else {
            format!("{} of {total} installed — download or switch anytime", installed_models.len())
        };
        card(ui, |ui| {
            disclosure_header(ui, "model_library", "Model library", &lib_sub, None, &mut lib_open);
            if lib_open {
                row_sep(ui);
                let filter_id = ui.id().with("ai_model_filter");
                let mut filter = ui.data(|d| d.get_temp::<ModelFilter>(filter_id)).unwrap_or(ModelFilter::All);
                segmented_centered(
                    ui,
                    "ai_model_filter",
                    &mut filter,
                    &[
                        (ModelFilter::All, "All"),
                        (ModelFilter::Vision, "Vision"),
                        (ModelFilter::TextOnly, "Text only"),
                    ],
                    76.0,
                );
                ui.add_space(4.0);
                ui.vertical_centered(|ui| {
                    ui.label(egui::RichText::new("Hover a model for VRAM info").color(MUTED()).size(11.5));
                });
                ui.data_mut(|d| d.insert_temp(filter_id, filter));
                ui.add_space(10.0);

                let visible: Vec<GemmaModel> = GemmaModel::ALL
                    .into_iter()
                    .filter(|m| match filter {
                        ModelFilter::All => true,
                        ModelFilter::Vision => m.sees_images(),
                        ModelFilter::TextOnly => !m.sees_images(),
                    })
                    .collect();

                let n = visible.len();
                for (i, m) in visible.into_iter().enumerate() {
                    let is_installed = m.installed();
                    let is_active = settings.ai_gemma_model == m && is_installed;
                    let is_downloading = downloading_model == Some(m);
                    let cap = if m.sees_images() { "Vision" } else { "Text only" };

                    ui.horizontal(|ui| {
                        let text_w = (ui.available_width() - 118.0).max(0.0);
                        let info_resp = ui
                            .vertical(|ui| {
                                ui.set_width(text_w);
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 2.0);
                                    ui.label(egui::RichText::new(m.label()).color(TEXT()).font(bold(13.5)));
                                    if m == GemmaModel::D31B {
                                        status_pill(ui, "Recommended", crate::theme::ACCENT1());
                                    }
                                });
                                ui.add_space(2.0);
                                ui.label(
                                    egui::RichText::new(format!("{} · {} · {}", m.size_label(), cap, m.tagline()))
                                        .color(MUTED())
                                        .size(12.0),
                                );
                            })
                            .response;
                        info_resp.on_hover_text(m.hint());

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if is_downloading {
                                let pct = llm.download.as_ref().map(|d| d.pct()).unwrap_or(0);
                                status_pill(ui, &format!("{pct}%"), crate::theme::ACCENT1());
                            } else if is_active {
                                status_pill(ui, "Active", GREEN);
                            } else if is_installed {
                                if button(ui, "Use").clicked() {
                                    settings.ai_gemma_model = m;
                                    llm.set_model(m);
                                }
                            } else {
                                ui.add_enabled_ui(llm.download.is_none(), |ui| {
                                    if button(ui, "Download").clicked() {
                                        if installed_models.is_empty() {
                                            settings.ai_gemma_model = m;
                                            llm.set_model(m);
                                        }
                                        llm.start_download(m);
                                    }
                                });
                            }
                        });
                    });
                    if i + 1 < n {
                        row_sep(ui);
                    }
                }
            }
        });
        ui.add_space(18.0);
    }
    ui.data_mut(|d| d.insert_temp(lib_open_id, lib_open));

    // --- Natural voice (OmniVoice): calm 1-row card with collapsible voice options ---
    if llm.usable() {
        let voice_open_id = ui.id().with("ai_voice_options_open");
        let mut voice_open = ui.data(|d| d.get_temp::<bool>(voice_open_id)).unwrap_or(false);

        if llm.voice.installed {
            let runs_on = llm.voice.runs_on_line();
            let sub = runs_on.as_deref().unwrap_or("Used by Listen buttons across AI Chat.");
            card(ui, |ui| {
                disclosure_header(
                    ui,
                    "omnivoice_options",
                    "Natural voice (OmniVoice)",
                    sub,
                    Some(("Installed", GREEN)),
                    &mut voice_open,
                );

                // Always surface a GPU upgrade right away so it isn't missed.
                if let Some(gpu) = llm.voice.gpu_upgrade(ui.ctx()) {
                    row_sep(ui);
                    let note = if gpu.to_ascii_lowercase().contains("nvidia") {
                        format!("{gpu} can run OmniVoice much faster. Installs NVIDIA PyTorch (a few GB).")
                    } else {
                        format!("{gpu} can run OmniVoice much faster. Installs AMD ROCm PyTorch (Adrenalin 26.2.2+).")
                    };
                    row(ui, "GPU acceleration available", Some(&note), |ui| {
                        if accent_button(ui, "Set up GPU").clicked() {
                            llm.voice.start_setup(ui.ctx());
                        }
                    });
                }

                if voice_open {
                    row_sep(ui);
                    ui.label(egui::RichText::new("Voice description").color(TEXT()).font(bold(13.0)));
                    ui.add_space(4.0);
                    let resp = pill_field(
                        ui,
                        f32::INFINITY,
                        crate::emoji::TextEdit::singleline(&mut settings.ai_voice_style).hint_text(crate::voice::DEFAULT_STYLE),
                    );
                    if resp.changed() {
                        llm.voice.style.clone_from(&settings.ai_voice_style);
                    }
                    hint(
                        ui,
                        "Comma-separated attributes: gender · age · pitch · whisper · accent (e.g. \"male, low pitch, british accent\").",
                    );

                    // Voice cloning: speak in the voice of a short recording.
                    row_sep(ui);
                    ui.label(egui::RichText::new("Voice cloning sample").color(TEXT()).font(bold(13.0)));
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        if button(ui, "Choose audio…").clicked()
                            && let Some(p) = rfd::FileDialog::new()
                                .add_filter("Audio", &["wav", "flac", "mp3", "ogg", "m4a"])
                                .pick_file()
                        {
                            settings.ai_voice_ref_audio = p.to_string_lossy().to_string();
                            llm.voice.ref_audio.clone_from(&settings.ai_voice_ref_audio);
                        }
                        // The floating always-on-top recorder: capture a voice off
                        // whatever is playing (YouTube, a game) as the sample.
                        let mic = egui::include_image!("../icons/mic.svg");
                        if icon_button(ui, mic, "Record what's playing (floating mic stays on top of other apps)")
                            .clicked()
                        {
                            llm.voice.rec.open = true;
                        }
                        if !settings.ai_voice_ref_audio.is_empty() {
                            let name = std::path::Path::new(&settings.ai_voice_ref_audio)
                                .file_name()
                                .map(|n| n.to_string_lossy().to_string())
                                .unwrap_or_default();
                            ui.add_space(2.0);
                            // A long name is cut short (whole on hover), so the
                            // remove button stays on the card.
                            let name_w = (ui.available_width() - 32.0).max(40.0);
                            ui.scope(|ui| {
                                ui.set_max_width(name_w);
                                ui.add(
                                    egui::Label::new(egui::RichText::new(name).color(MUTED()).size(12.0)).truncate(),
                                );
                            });
                            if clear_button(ui, "Remove the sample").clicked() {
                                settings.ai_voice_ref_audio.clear();
                                llm.voice.ref_audio.clear();
                            }
                        }
                    });
                    if !settings.ai_voice_ref_audio.is_empty() {
                        ui.add_space(6.0);
                        let resp = pill_field(
                            ui,
                            f32::INFINITY,
                            crate::emoji::TextEdit::singleline(&mut settings.ai_voice_ref_text)
                                .hint_text("Type the exact transcript of the recording"),
                        );
                        if resp.changed() {
                            llm.voice.ref_text.clone_from(&settings.ai_voice_ref_text);
                        }
                    }
                    hint(
                        ui,
                        "Use a clean 3–10 s recording plus its transcript to override the voice description above.",
                    );

                    row_sep(ui);
                    row(
                        ui,
                        "Repair voice install",
                        Some("Re-checks your GPU and repairs PyTorch without redownloading the model."),
                        |ui| {
                            if button(ui, "Set up again").clicked() {
                                llm.voice.start_setup(ui.ctx());
                            }
                        },
                    );
                }
            });
            ui.add_space(18.0);
            ui.data_mut(|d| d.insert_temp(voice_open_id, voice_open));
        } else if llm.voice.setting_up {
            section(ui, "Natural voice (OmniVoice)", |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.add(egui::Spinner::new().size(14.0).color(MUTED()));
                    ui.label(egui::RichText::new(&llm.voice.setup_status).color(MUTED()).size(12.0));
                });
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
            });
        } else {
            section(ui, "Natural voice (OmniVoice)", |ui| {
                row(
                    ui,
                    "Neural speech for Listen",
                    Some("Optional one-time local download (several GB). Falls back to system voice until ready."),
                    |ui| {
                        if accent_button(ui, "Set up voice").clicked() {
                            llm.voice.start_setup(ui.ctx());
                        }
                    },
                );
                if llm.voice.setup_failed {
                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new(format!("Setup failed: {}", llm.voice.setup_status))
                            .color(egui::Color32::from_rgb(210, 70, 70))
                            .size(12.0),
                    );
                }
            });
        }
    }
}

/// The FTP/FTPS tab: connection details for the remote-folder browser. While
/// FTP mode is on, the top bar's folder button opens the remote browser
/// (`src/ftp.rs`) instead of the local folder picker.
fn ftp_tab(ui: &mut egui::Ui, settings: &mut Settings, ftp: &mut crate::ftp::FtpState) {
    section(ui, "FTP mode", |ui| {
        toggle_row(
            ui,
            "Browse an FTP server",
            Some("Replaces the folder button with a remote browser; images cache locally for viewing and tagging."),
            &mut settings.ftp_enabled,
        );
    });

    section(ui, "Server", |ui| {
        let field = |ui: &mut egui::Ui, value: &mut String, hint_text: &str, password: bool| {
            pill_field(
                ui,
                ROW_CONTROL_W - 8.0,
                crate::emoji::TextEdit::singleline(value).password(password).hint_text(hint_text),
            )
        };

        row(ui, "Host", None, |ui| {
            field(ui, &mut settings.ftp_host, "ftp.example.com", false);
        });
        row_sep(ui);
        row(ui, "Port", None, |ui| {
            let mut port = settings.ftp_port as u32;
            pill_number(ui, 96.0, egui::DragValue::new(&mut port).range(1..=65535));
            settings.ftp_port = port as u16;
        });
        row_sep(ui);
        row(ui, "Username", None, |ui| {
            field(ui, &mut settings.ftp_user, "anonymous", false);
        });
        row_sep(ui);
        row(ui, "Password", Some("Stored encrypted on this device."), |ui| {
            // The password is stored encrypted (src/secret.rs), never in the
            // plain settings file — save it whenever the field changes.
            let pass = ftp.ensure_password();
            let mut pass_edit = pass.clone();
            if field(ui, &mut pass_edit, "", true).changed() {
                *pass = pass_edit;
                crate::ftp::save_password(pass);
            }
        });
        row_sep(ui);
        toggle_row(
            ui,
            "Use FTPS (TLS)",
            Some("Encrypts the connection with explicit TLS before logging in."),
            &mut settings.ftp_secure,
        );
    });

    section(ui, "Connection", |ui| {
        ftp.poll_test();
        row(
            ui,
            "Test server details",
            Some("Verify the host, credentials, and TLS mode before browsing."),
            |ui| {
                let testing = ftp.testing();
                let label = if testing { "Testing…" } else { "Test connection" };
                if crate::scan::pill(ui, label, crate::scan::Pill::Accent, None, !testing).clicked() {
                    let params = ftp.params(settings);
                    ftp.start_test(params);
                }
                if testing {
                    ui.add_space(8.0);
                    ui.add(egui::Spinner::new().size(16.0).color(MUTED()));
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(150));
                }
            },
        );
        if let Some(status) = &ftp.test_status {
            ui.add_space(6.0);
            match status {
                Ok(msg) => {
                    ui.label(egui::RichText::new(msg).color(egui::Color32::from_rgb(46, 160, 67)).size(12.0));
                }
                Err(e) => {
                    ui.label(egui::RichText::new(e).color(egui::Color32::from_rgb(210, 70, 70)).size(12.0));
                }
            }
        }
    });
}

/// How far the tab body's scrollbar is pushed into the window's 18-point
/// margin: all of it but a point, so the bar rides the popup's edge.
pub(crate) const SCROLL_GUTTER: f32 = 17.0;

/// [`crate::edge_scroll_ui`] for the Settings and AI Settings tab body, with
/// the bar on the window's edge. A window clips its content a few points past
/// its inner rect, and a scroll area pulls its bar back inside the clip — so
/// the clip is widened to the gutter, or the bar stays in by the content.
pub(crate) fn window_edge_scroll_ui(ui: &mut egui::Ui) -> egui::Ui {
    let mut child = crate::edge_scroll_ui(ui, SCROLL_GUTTER);
    let mut clip = child.clip_rect();
    clip.max.x = clip.max.x.max(child.max_rect().right());
    child.set_clip_rect(clip);
    child
}

/// Shared sidebar geometry for Settings and AI Settings windows.
pub(crate) const SIDEBAR_W: f32 = 136.0;
pub(crate) const SIDEBAR_GAP: f32 = 16.0;
pub(crate) const SIDEBAR_DIVIDER_X: f32 = 144.0;

/// Status dot shown at the right edge of a sidebar tab.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TabDot {
    None,
    /// Red dot indicating an update or item needing attention.
    Alert,
    /// Green dot: the tab's feature is switched on.
    Active,
}

/// One row of the settings sidebar.
fn tab_button(
    ui: &mut egui::Ui,
    settings: &mut Settings,
    tab: SettingsTab,
    label: &str,
    dot: TabDot,
) {
    // The Advanced page is a part of General.
    let on_show = if settings.tab == SettingsTab::Advanced { SettingsTab::General } else { settings.tab };
    if side_tab(ui, on_show == tab, label, dot) {
        settings.tab = tab;
    }
}

/// One sidebar tab row of a settings-style window (Settings and AI Settings):
/// left-aligned bold label inside a full pill, accent-filled
/// when selected (ringed under Liquid Glass), with a quiet hover wash and an
/// optional right-edge status dot. True when clicked.
pub(crate) fn side_tab(
    ui: &mut egui::Ui,
    selected: bool,
    label: &str,
    dot: TabDot,
) -> bool {
    let ringed = selected && crate::theme::liquid_markers().is_some();
    let fresh = fresh();
    let w = (ui.available_width() - 10.0).max(40.0);
    let h = 34.0;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::RadioButton, true, selected, label));
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let radius = egui::CornerRadius::same(if fresh { 17 } else { 10 });
        let hot = resp.hovered() || resp.has_focus();

        if ringed {
            let (ring, sheen) = if crate::theme::is_light() {
                (TEXT().gamma_multiply(0.55), egui::Color32::from_white_alpha(70))
            } else {
                (egui::Color32::from_white_alpha(210), egui::Color32::from_white_alpha(14))
            };
            p.rect_filled(rect, radius, sheen);
            p.rect_stroke(rect, radius, egui::Stroke::new(1.5_f32, ring), egui::StrokeKind::Inside);
        } else if selected {
            let fill = if fresh { crate::theme::selection_outline() } else { crate::theme::ACCENT1() };
            p.rect_filled(rect, radius, fill);
        } else if hot {
            p.rect_filled(rect, radius, TEXT().gamma_multiply(0.06));
        }

        let ink = if selected && !ringed {
            egui::Color32::WHITE
        } else if selected || hot {
            TEXT()
        } else {
            TEXT().gamma_multiply(0.86)
        };

        let text_x = rect.left() + 12.0;

        let font = if fresh { bold(13.0) } else { egui::FontId::proportional(13.0) };
        let dot_room = if dot == TabDot::None { 10.0 } else { 22.0 };
        let mut job = egui::text::LayoutJob::simple_singleline(label.to_string(), font, ink);
        job.wrap = egui::text::TextWrapping::truncate_at_width((rect.right() - dot_room - text_x).max(0.0));
        let galley = p.layout_job(job);
        p.galley(egui::pos2(text_x, rect.center().y - galley.size().y / 2.0), galley, ink);

        let dot_color = match dot {
            TabDot::None => None,
            TabDot::Alert => Some(egui::Color32::from_rgb(230, 70, 70)),
            TabDot::Active => Some(egui::Color32::from_rgb(46, 160, 67)),
        };
        if let Some(col) = dot_color {
            let center = egui::pos2(rect.right() - 12.0, rect.center().y);
            if selected && !ringed {
                // Thin light ring so the red dot stays crisp on accent pills.
                p.circle_filled(center, 4.8, egui::Color32::from_white_alpha(210));
            }
            p.circle_filled(center, 3.5, col);
        }
    }
    resp.clicked()
}

/// Pinned header at the top of the right content pane in Settings and AI
/// Settings: bold tab title + concise 1-line subtitle on the left, subtle
/// circular close button on the right, and a hairline separator below.
/// Returns true when the close button is clicked.
pub(crate) fn tab_header(ui: &mut egui::Ui, title: &str, subtitle: &str) -> bool {
    tab_header_with(ui, title, subtitle, None).is_some()
}

/// What was clicked in a tab's header.
#[derive(Clone, Copy, PartialEq, Debug)]
enum HeaderClick {
    Close,
    Back,
}

/// [`tab_header`], for a page reached from another one too: with `back` (the
/// button's tip) there's a button before the title that leads back there.
fn tab_header_with(ui: &mut egui::Ui, title: &str, subtitle: &str, back: Option<&str>) -> Option<HeaderClick> {
    let mut clicked = None;
    ui.horizontal_top(|ui| {
        if let Some(tip) = back {
            if back_button(ui, tip) {
                clicked = Some(HeaderClick::Back);
            }
            ui.add_space(10.0);
        }
        let text_w = (ui.available_width() - 36.0).max(40.0);
        ui.vertical(|ui| {
            ui.set_width(text_w);
            ui.label(egui::RichText::new(title).color(TEXT()).font(bold(17.5)));
            ui.add_space(2.0);
            ui.label(egui::RichText::new(subtitle).color(MUTED()).size(12.0));
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
            if close_button(ui, "Close (Esc)") {
                clicked = Some(HeaderClick::Close);
            }
        });
    });
    ui.add_space(10.0);
    let (line, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover());
    ui.painter().hline(line.x_range(), line.center().y, egui::Stroke::new(1.0_f32, hairline()));
    ui.add_space(10.0);
    clicked
}

/// The button back to the page this one was opened from: a chevron in a
/// circle. True when clicked.
pub(crate) fn back_button(ui: &mut egui::Ui, tip: &str) -> bool {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(32.0, 32.0), egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, "Back"));
    let resp = resp.on_hover_text(tip).on_hover_cursor(egui::CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let hot = resp.hovered() || resp.has_focus();
        let p = ui.painter();
        p.circle_filled(rect.center(), 16.0, TEXT().gamma_multiply(if hot { 0.16 } else { 0.08 }));
        paint_side_chevron(p, rect.center() - egui::vec2(1.0, 0.0), -1.0, TEXT());
    }
    resp.clicked()
}

/// A window's close button (Settings, AI Settings, Find Issues): the app's ×,
/// in a quiet circle under the pointer. True when clicked.
pub(crate) fn close_button(ui: &mut egui::Ui, tip: &str) -> bool {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, "Close"));
    let resp = resp.on_hover_text(tip).on_hover_cursor(egui::CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let hot = resp.hovered() || resp.has_focus();
        if hot {
            ui.painter().circle_filled(rect.center(), 14.0, TEXT().gamma_multiply(0.08));
        }
        let tint = crate::theme::icon_tint(if hot { TEXT() } else { MUTED() });
        let at = egui::Rect::from_center_size(rect.center(), egui::vec2(18.0, 18.0));
        egui::Image::new(egui::include_image!("../icons/close.svg")).tint(tint).paint_at(ui, at);
    }
    resp.clicked()
}

/// A compact status pill badge (e.g. "Installed", "Recommended", "Linked",
/// "Confirmed", "GPU (Vulkan)").
pub(crate) fn status_pill(ui: &mut egui::Ui, label: &str, color: egui::Color32) {
    let neutral = color == MUTED();
    let ink = if neutral {
        MUTED()
    } else if crate::theme::is_light() {
        color.lerp_to_gamma(egui::Color32::BLACK, 0.2)
    } else {
        color.lerp_to_gamma(egui::Color32::WHITE, 0.35)
    };
    let fill = if neutral { TEXT().gamma_multiply(0.07) } else { color.gamma_multiply(0.16) };
    let rim = if neutral { hairline() } else { color.gamma_multiply(0.38) };
    let galley = ui.painter().layout_no_wrap(label.to_string(), bold(10.5), ink);
    let size = galley.size() + egui::vec2(14.0, 6.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let r = rect.height() / 2.0;
        p.rect_filled(rect, r, fill);
        p.rect_stroke(rect, r, egui::Stroke::new(1.0_f32, rim), egui::StrokeKind::Inside);
        p.galley(rect.center() - galley.size() / 2.0, galley, ink);
    }
}

/// A destructive red pill button matching [`button`]'s height and pill shape,
/// for confirmed delete/clear actions.
pub(crate) fn danger_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    const RED: egui::Color32 = egui::Color32::from_rgb(192, 52, 52);
    let galley = ui.painter().layout_no_wrap(label.to_string(), bold(12.5), egui::Color32::WHITE);
    let size = egui::vec2(galley.size().x + 30.0, 32.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, label));
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let fill = if resp.is_pointer_button_down_on() {
            RED.lerp_to_gamma(egui::Color32::BLACK, 0.14)
        } else if resp.hovered() || resp.has_focus() {
            RED.lerp_to_gamma(egui::Color32::WHITE, 0.10)
        } else {
            RED
        };
        let p = ui.painter();
        p.rect_filled(rect, rect.height() / 2.0, fill);
        p.galley(rect.center() - galley.size() / 2.0, galley, egui::Color32::WHITE);
    }
    resp
}

/// A settings group, macOS System Settings style: an uppercase muted header
/// above a rounded card (PANEL-flat with a faint edge) holding the controls —
/// typically [`row`]s separated by [`row_sep`] hairlines.
pub(crate) fn section(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui)) {
    ui.add_space(4.0);
    if fresh() {
        // Small, bold and spaced out, indented slightly to align with the
        // rounded card corners below.
        ui.horizontal(|ui| {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(title.to_uppercase()).color(MUTED()).font(bold(10.0)).extra_letter_spacing(1.1),
            );
        });
        ui.add_space(7.0);
    } else {
        ui.label(egui::RichText::new(title.to_uppercase()).color(MUTED()).strong().size(11.0));
        ui.add_space(5.0);
    }
    card(ui, add);
}

/// A [`section`]'s rounded card without the header line.
pub(crate) fn card(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    let frame = if fresh() {
        egui::Frame::new()
            .fill(card_fill())
            .stroke(egui::Stroke::new(1.0_f32, hairline()))
            .corner_radius(egui::CornerRadius::same(18))
            .inner_margin(egui::Margin::same(16))
    } else {
        egui::Frame::new()
            .fill(PANEL())
            .stroke(egui::Stroke::new(1.0_f32, EDGE()))
            .corner_radius(egui::CornerRadius::same(12))
            .inner_margin(egui::Margin::symmetric(12, 10))
    };
    frame.show(ui, |ui| {
        ui.set_width(ui.available_width());
        add(ui);
    });
    ui.add_space(14.0);
}

/// Width reserved for a row's right-aligned control (dropdown, slider, text field…).
const ROW_CONTROL_W: f32 = 184.0;
/// Width reserved for a row whose right-aligned control is just a toggle switch
/// (40px wide + 20px breathing room), so descriptions stay wide and scannable.
const SWITCH_CONTROL_W: f32 = 60.0;

/// One settings row: the label (with an optional muted description wrapping
/// beneath it) on the left, `control` right-aligned — macOS style.
pub(crate) fn row(ui: &mut egui::Ui, label: &str, sub: Option<&str>, control: impl FnOnce(&mut egui::Ui)) {
    row_with(ui, label, sub, ROW_CONTROL_W, control);
}

/// Like [`row`], reserving only enough space on the right for a [`switch`] so
/// the label and description get the rest of the card width.
pub(crate) fn switch_row(ui: &mut egui::Ui, label: &str, sub: Option<&str>, control: impl FnOnce(&mut egui::Ui)) {
    row_with(ui, label, sub, SWITCH_CONTROL_W, control);
}

/// Convenience [`switch_row`] for a plain boolean preference.
pub(crate) fn toggle_row(ui: &mut egui::Ui, label: &str, sub: Option<&str>, on: &mut bool) -> egui::Response {
    let mut out = None;
    switch_row(ui, label, sub, |ui| {
        out = Some(switch(ui, on));
    });
    out.expect("switch_row always runs its control closure")
}

/// A row that opens a page of its own: `value` (what's set there) and a
/// chevron at the end, and all of it a button.
fn nav_row(ui: &mut egui::Ui, label: &str, sub: &str, value: &str) -> egui::Response {
    let wash = ui.painter().add(egui::Shape::Noop);
    let row = ui.scope(|ui| {
        row_with(ui, label, Some(sub), SWITCH_CONTROL_W, |ui| {
            let (at, _) = ui.allocate_exact_size(egui::vec2(12.0, 16.0), egui::Sense::hover());
            paint_side_chevron(ui.painter(), at.center(), 1.0, MUTED());
            ui.label(egui::RichText::new(value).color(MUTED()).size(12.5));
        });
    });
    // Over the row's own labels, so a click on those counts too.
    let rect = row.response.rect.expand2(egui::vec2(8.0, 8.0));
    let resp = ui.interact(rect, ui.id().with(("nav_row", label)), egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, label));
    if resp.hovered() || resp.has_focus() {
        ui.painter().set(wash, egui::Shape::rect_filled(rect, 12.0, TEXT().gamma_multiply(0.05)));
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// One settings row with an explicit `control_w` reservation on the right.
pub(crate) fn row_with(
    ui: &mut egui::Ui,
    label: &str,
    sub: Option<&str>,
    control_w: f32,
    control: impl FnOnce(&mut egui::Ui),
) {
    // A lone label centres on a control that stands taller than it (a
    // slider). The control's height is only known once it's laid out, so the
    // label's top padding is last frame's, kept under the row's own id (the
    // next auto id: rows with the same label in sibling cards each get theirs).
    let pad_id = ui.next_auto_id().with("row_label_pad");
    let pad = if sub.is_none() { ui.data(|d| d.get_temp::<f32>(pad_id)).unwrap_or(0.0) } else { 0.0 };
    ui.horizontal(|ui| {
        // Never negative: a window's first frame (still sizing itself) can
        // have no room at all, and egui panics on a negative width.
        let text_w = (ui.available_width() - control_w).max(0.0);
        let text = ui.vertical(|ui| {
            ui.set_width(text_w);
            ui.add_space(pad);
            if fresh() {
                // A bold label over a muted line, as in Find Issues.
                ui.label(egui::RichText::new(label).color(TEXT()).font(bold(13.5)));
                if let Some(s) = sub {
                    ui.add_space(3.0);
                    ui.label(egui::RichText::new(s).color(MUTED()).size(12.0));
                }
            } else {
                ui.label(egui::RichText::new(label).color(TEXT()).size(13.0));
                if let Some(s) = sub {
                    ui.add_space(1.0);
                    ui.label(egui::RichText::new(s).color(MUTED()).size(10.5));
                }
            }
        });
        let control = ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), control);
        if sub.is_none() {
            let label_h = text.response.rect.height() - pad;
            let want = ((control.response.rect.height() - label_h) / 2.0).max(0.0);
            if (want - pad).abs() > 0.5 {
                ui.data_mut(|d| d.insert_temp(pad_id, want));
                ui.ctx().request_repaint();
            }
        }
    });
}

/// A pill-shaped colour swatch that opens egui's colour picker in a popup on
/// click — the row-control companion for colour settings. egui's own colour
/// button hard-caps its corner radius at 2px (the alpha checker grid can't
/// round), so we paint our own pill. Returns true when the colour was edited.
fn color_pill(ui: &mut egui::Ui, rgb: &mut [u8; 3]) -> bool {
    let mut col = egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
    let mut changed = false;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(46.0, 18.0), egui::Sense::click());
    let radius = rect.height() / 2.0;
    ui.painter().rect_filled(rect, radius, col);
    ui.painter().rect_stroke(rect, radius, egui::Stroke::new(1.0_f32, EDGE()), egui::StrokeKind::Inside);
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    // Closes on a click outside only: egui's default closes a popup on ANY
    // click, inside it too, so clicking in the colour square or the hue bar,
    // or into a number field to type a value, shut the picker at once.
    egui::Popup::from_toggle_button_response(&resp)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            // The picker's saturation square / hue bar are sized by `slider_width`;
            // the default leaves them much narrower than the U8/RGB header row, so
            // the popup showed a big empty gap on the right. Widen them to fill it.
            ui.spacing_mut().slider_width = 260.0;
            if egui::widgets::color_picker::color_picker_color32(
                ui,
                &mut col,
                egui::widgets::color_picker::Alpha::Opaque,
            ) {
                *rgb = [col.r(), col.g(), col.b()];
                changed = true;
            }
        });
    changed
}

/// Control for an optional colour override: the pill picker is always shown —
/// editing it activates the override — and once active a small Reset button
/// appears beside it that returns to the theme's own colour. While no override
/// is active the pill tracks `theme_col` (the theme's current colour), so it
/// always shows the colour actually in use and the picker starts from it.
fn override_pill(ui: &mut egui::Ui, enabled: &mut bool, rgb: &mut [u8; 3], theme_col: egui::Color32) {
    if !*enabled {
        *rgb = [theme_col.r(), theme_col.g(), theme_col.b()];
    }
    // The row control lays out right-to-left: pill first (rightmost), Reset
    // to its left.
    if color_pill(ui, rgb) {
        *enabled = true;
    }
    if *enabled {
        ui.add_space(10.0);
        if button(ui, "Reset").on_hover_text("Back to the theme's colour").clicked() {
            *enabled = false;
        }
    }
}

/// The hairline between two [`row`]s of a card.
pub(crate) fn row_sep(ui: &mut egui::Ui) {
    let fresh = fresh();
    let gap = if fresh { 11.0 } else { 7.0 };
    ui.add_space(gap);
    let (r, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover());
    if fresh {
        ui.painter().hline((r.left() + 4.0)..=(r.right() - 4.0), r.center().y, egui::Stroke::new(1.0_f32, hairline()));
    } else {
        ui.painter().hline(r.x_range(), r.center().y, egui::Stroke::new(1.0_f32, EDGE()));
    }
    ui.add_space(gap);
}

/// A macOS-style sliding toggle switch. Clicking flips `on`; the knob and
/// track colour animate between states. Liquid Glass has its own Apple-style
/// interactive switch: elongated white pill at rest that morphs into a clear,
/// magnifying Liquid Glass droplet with spring bounce and drag support
/// (`src/settings/glass_switch.rs`).
pub(crate) fn switch(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    if crate::theme::liquid_markers().is_some() {
        return glass_switch::show(ui, on);
    }
    let (rect, mut resp) = ui.allocate_exact_size(egui::vec2(40.0, 22.0), egui::Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let t = ui.ctx().animate_bool(resp.id, *on);
    let off = if crate::theme::is_light() {
        egui::Color32::from_gray(200)
    } else {
        egui::Color32::from_gray(62)
    };
    let track = mix(off, crate::theme::ACCENT1(), t);
    let radius = rect.height() / 2.0;
    ui.painter().rect_filled(rect, radius, track);
    ui.painter().rect_stroke(rect, radius, egui::Stroke::new(1.0_f32, EDGE()), egui::StrokeKind::Inside);
    let x = egui::lerp((rect.left() + 11.0)..=(rect.right() - 11.0), t);
    ui.painter().circle_filled(egui::pos2(x, rect.center().y), 8.0, egui::Color32::WHITE);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Linear blend from `a` to `b` by `t` (0..1).
fn mix(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    egui::Color32::from(egui::Rgba::from(a) * (1.0 - t) + egui::Rgba::from(b) * t)
}

/// A small muted explanatory line, shown under a control.
pub(crate) fn hint(ui: &mut egui::Ui, text: &str) {
    ui.add_space(2.0);
    ui.label(egui::RichText::new(text).color(MUTED()).size(if fresh() { 12.0 } else { 11.0 }));
}

/// A "label: value" row of small text (`size` points, the label muted). On
/// one line it's laid out as it always was; a value too long for that wraps
/// in what's left of the row, beside a label kept to half of it. (Left to run
/// on, a long value — an archive's name, a LoRA's note — widened the window
/// its row is in.)
pub(crate) fn label_value_row(ui: &mut egui::Ui, label: &str, value: &str, size: f32) {
    let width = |text: &str| {
        ui.fonts_mut(|f| f.layout_no_wrap(text.to_string(), egui::FontId::proportional(size), TEXT())).size().x
    };
    let fits = width(label) + ui.spacing().item_spacing.x + width(value) <= ui.available_width();
    let label = egui::RichText::new(label).color(MUTED()).size(size);
    let value = egui::RichText::new(value).color(TEXT()).size(size);
    if fits {
        ui.horizontal(|ui| {
            ui.label(label);
            ui.label(value);
        });
    } else {
        ui.horizontal_top(|ui| {
            ui.scope(|ui| {
                ui.set_max_width(ui.available_width() * 0.5);
                ui.add(egui::Label::new(label).truncate());
            });
            ui.add(egui::Label::new(value).wrap());
        });
    }
}

/// A one-line text box as Find Issues' folder field has it: a sunk pill,
/// ringed in the accent colour while it's being typed in. `width` may be
/// `f32::INFINITY` (all there is).
pub(crate) fn pill_field(ui: &mut egui::Ui, width: f32, edit: crate::emoji::TextEdit<'_>) -> egui::Response {
    let edge = if liquid_main() { EDGE() } else { egui::Color32::TRANSPARENT };
    let (fill, edge) = window_box(ui).unwrap_or((well_fill(), edge));
    pill_field_in(ui, width, edit, fill, edge)
}

/// The fill and outline of a box to type in (and of a dropdown beside it) in
/// a window of its own: Settings, AI Settings, Create Backup, Find Issues,
/// Link… Lifted off the card it's on and outlined: sunk into it as on the
/// panels, the box all but vanished, and under Liquid Glass it did (glass on
/// a glass card is only a faint tint). `None` on the side panels and the
/// cards that pop out of them, whose boxes keep their own look.
pub(crate) fn window_box(ui: &egui::Ui) -> Option<(egui::Color32, egui::Color32)> {
    let fill = if crate::theme::is_light() { egui::Color32::WHITE } else { TEXT().gamma_multiply(0.12) };
    (ui.layer_id().order == egui::Order::Middle).then(|| (fill, TEXT().gamma_multiply(0.25)))
}

/// The outline of a box under the pointer: a little stronger than at rest.
fn hot_edge(ui: &egui::Ui) -> egui::Color32 {
    TEXT().gamma_multiply(if window_box(ui).is_some() { 0.4 } else { 0.18 })
}

/// [`pill_field`] in the left panel's search-bar colours (PANEL fill, faint
/// EDGE outline), for text boxes on cards rather than in Settings rows.
pub(crate) fn panel_pill_field(ui: &mut egui::Ui, width: f32, edit: crate::emoji::TextEdit<'_>) -> egui::Response {
    pill_field_in(ui, width, edit, PANEL(), EDGE())
}

/// The face of the text around a control (bold where a view asked for
/// [`crate::tag_manager::use_bold`]), at `size`.
fn face_around(ui: &egui::Ui, size: f32) -> egui::FontId {
    egui::FontId::new(size, egui::TextStyle::Body.resolve(ui.style()).family)
}

/// A [`pill_field`] filled `fill`, outlined `edge` until it has focus.
fn pill_field_in(
    ui: &mut egui::Ui,
    width: f32,
    edit: crate::emoji::TextEdit<'_>,
    fill: egui::Color32,
    edge: egui::Color32,
) -> egui::Response {
    let h = 32.0;
    let w = if width.is_finite() { width } else { ui.available_width() };
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::hover());
    // The pill goes under the text: its slot is taken first, filled in once
    // the field says whether it has focus.
    let bg = ui.painter().add(egui::Shape::Noop);
    let inner = rect.shrink2(egui::vec2(14.0, 0.0));
    let resp = ui.put(
        inner,
        edit.frame(egui::Frame::NONE)
            .margin(egui::Margin::ZERO)
            .font(face_around(ui, 13.0))
            // Explicit: the Light theme's widget text is white (for its blue
            // buttons), which made typed text white on a light field.
            .text_color(TEXT())
            .vertical_align(egui::Align::Center)
            .desired_width(inner.width()),
    );
    let ring = if resp.has_focus() { crate::theme::selection_outline() } else { edge };
    ui.painter().set(
        bg,
        egui::epaint::RectShape::new(rect, h / 2.0, fill, egui::Stroke::new(1.0_f32, ring), egui::StrokeKind::Inside),
    );
    resp
}

/// A multi-line text box to match [`pill_field`]: the same sunk fill and
/// accent ring, with rounded corners instead of round ends. Full width.
pub(crate) fn well_box(ui: &mut egui::Ui, edit: crate::emoji::TextEdit<'_>) -> egui::Response {
    // As in pill_field: the well's slot first, filled in once the size and
    // focus are known.
    let bg = ui.painter().add(egui::Shape::Noop);
    let (fill, edge) = window_box(ui).unwrap_or((well_fill(), egui::Color32::TRANSPARENT));
    let out = egui::Frame::NONE.inner_margin(egui::Margin::symmetric(14, 9)).show(ui, |ui| {
        ui.add(
            edit.frame(egui::Frame::NONE)
                .margin(egui::Margin::ZERO)
                .font(egui::FontId::proportional(13.0))
                .text_color(TEXT())
                .desired_width(f32::INFINITY),
        )
    });
    let resp = out.inner;
    let ring = if resp.has_focus() { crate::theme::selection_outline() } else { edge };
    ui.painter().set(
        bg,
        egui::epaint::RectShape::new(
            out.response.rect,
            12.0,
            fill,
            egui::Stroke::new(1.0_f32, ring),
            egui::StrokeKind::Inside,
        ),
    );
    resp
}

/// A button in the Settings look: Find Issues' outline pill (src/scan.rs).
/// The one thing a card is there for gets [`accent_button`] instead.
pub(crate) fn button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    crate::scan::pill(ui, label, crate::scan::Pill::Outline, None, true)
}

/// Find Issues' accent pill: white bold text on the theme's accent.
pub(crate) fn accent_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    crate::scan::pill(ui, label, crate::scan::Pill::Accent, None, true)
}

/// A round [`button`] holding an icon (the voice recorder by Choose audio).
pub(crate) fn icon_button(ui: &mut egui::Ui, icon: egui::ImageSource<'_>, tip: &str) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(32.0, 32.0), egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, tip));
    let resp = resp.on_hover_text(tip).on_hover_cursor(egui::CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let hot = resp.hovered() || resp.has_focus();
        crate::scan::paint_outline(ui.painter(), rect, hot);
        let tint = crate::theme::icon_tint(if hot { TEXT() } else { MUTED() });
        let at = egui::Rect::from_center_size(rect.center(), egui::vec2(15.0, 15.0));
        egui::Image::new(icon).tint(tint).paint_at(ui, at);
    }
    resp
}

/// A small round ×, outlined only under the pointer: takes away what's
/// beside it (a picked file). The app's close icon rather than a "✕"
/// character, which not every system's fonts have.
pub(crate) fn clear_button(ui: &mut egui::Ui, tip: &str) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(24.0, 24.0), egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, tip));
    let resp = resp.on_hover_text(tip).on_hover_cursor(egui::CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let hot = resp.hovered() || resp.has_focus();
        if hot {
            ui.painter().rect_filled(rect, 12.0, TEXT().gamma_multiply(0.08));
        }
        let tint = crate::theme::icon_tint(if hot { TEXT() } else { MUTED() });
        let at = egui::Rect::from_center_size(rect.center(), egui::vec2(14.0, 14.0));
        egui::Image::new(egui::include_image!("../icons/close.svg")).tint(tint).paint_at(ui, at);
    }
    resp
}

/// A few short choices as one sunk pill (the [`pill_field`]s' well), the
/// chosen one filled in the theme's accent (glass under Liquid Glass) and
/// sliding over when it changes:
/// Link's Off / Host / Receiver. Each choice is `seg_w` wide. True when the
/// choice changed.
pub(crate) fn segmented<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    id_salt: &str,
    current: &mut T,
    options: &[(T, &str)],
    seg_w: f32,
) -> bool {
    const H: f32 = 34.0;
    const PAD: f32 = 3.0;
    let id = ui.id().with(("segmented", id_salt));
    let size = egui::vec2(seg_w * options.len() as f32 + 2.0 * PAD, H);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let seg = |i: f32| {
        egui::Rect::from_min_size(rect.min + egui::vec2(PAD + i * seg_w, PAD), egui::vec2(seg_w, H - 2.0 * PAD))
    };
    let chosen = options.iter().position(|o| o.0 == *current).unwrap_or(0);
    let mut changed = false;
    let mut hovered = None;
    for (i, (value, label)) in options.iter().enumerate() {
        let resp = ui.interact(seg(i as f32), id.with(i), egui::Sense::click());
        resp.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::RadioButton, true, i == chosen, *label));
        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        if resp.hovered() {
            hovered = Some(i);
        }
        if resp.clicked() && i != chosen {
            *current = *value;
            changed = true;
        }
    }
    let at = ui.ctx().animate_value_with_time(id.with("at"), chosen as f32, 0.18);
    if !ui.is_rect_visible(rect) {
        return changed;
    }
    let p = ui.painter();
    let well = if crate::theme::liquid_markers().is_some() { PANEL() } else { well_fill() };
    p.rect_filled(rect, H / 2.0, well);
    p.rect_stroke(rect, H / 2.0, egui::Stroke::new(1.0_f32, hairline()), egui::StrokeKind::Inside);
    let r = (H - 2.0 * PAD) / 2.0;
    if let Some(i) = hovered.filter(|&i| i != chosen) {
        p.rect_filled(seg(i as f32), r, TEXT().gamma_multiply(0.06));
    }
    // The chosen one: the accent, or under Liquid Glass a frosted lens of
    // glass raised out of the well.
    let glass = crate::liquid_glass::active();
    if glass {
        let cb = crate::liquid_glass::callback(seg(at), egui::CornerRadius::from(r), segment_glass(), p.opacity());
        p.add(egui::Shape::Callback(cb));
    } else {
        p.rect_filled(seg(at), r, crate::theme::selection_outline());
    }
    // The label of the chosen one: white on the accent, the text colour on
    // the glass (white glass in Light would swallow white text).
    let lit_ink = if glass { TEXT() } else { egui::Color32::WHITE };
    for (i, (_, label)) in options.iter().enumerate() {
        let lit = (1.0 - (at - i as f32).abs()).clamp(0.0, 1.0);
        let rest = if hovered == Some(i) { TEXT() } else { MUTED() };
        p.text(seg(i as f32).center(), egui::Align2::CENTER_CENTER, *label, bold(12.5), mix(rest, lit_ink, lit));
    }
    changed
}

/// [`segmented`], centred in the width its card has left.
pub(crate) fn segmented_centered<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    id_salt: &str,
    current: &mut T,
    options: &[(T, &str)],
    seg_w: f32,
) -> bool {
    let w = seg_w * options.len() as f32 + 6.0;
    let lead = ((ui.available_width() - w) / 2.0).max(0.0);
    ui.horizontal(|ui| {
        ui.add_space(lead);
        segmented(ui, id_salt, current, options, seg_w)
    })
    .inner
}

/// The glass of [`segmented`]'s chosen choice under Liquid Glass: a frosted
/// lens whose rim bends the card behind it, with a soft shadow.
fn segment_glass() -> crate::liquid_glass::Style {
    let light = crate::theme::is_light();
    crate::liquid_glass::Style {
        blur: 2.5,
        bezel: 7.0,
        refract: 4.0,
        tint: [1.0, 1.0, 1.0, if light { 0.72 } else { 0.2 }],
        vibrancy: 0.25,
        spec: 0.95,
        shadow: [0.0, 2.5, 8.0, if light { 0.2 } else { 0.42 }],
    }
}

/// A number box in the [`pill_field`]s' look (a sunk pill, ringed in the
/// accent while it's typed in), `width` wide: the port fields. `value`
/// keeps its own behaviour (its range, dragging or not).
pub(crate) fn pill_number(ui: &mut egui::Ui, width: f32, value: egui::DragValue<'_>) -> egui::Response {
    let well = if crate::theme::liquid_markers().is_some() { PANEL() } else { well_fill() };
    let rest = if liquid_main() { EDGE() } else { egui::Color32::TRANSPARENT };
    let (well, rest) = window_box(ui).unwrap_or((well, rest));
    let hot = hot_edge(ui);
    // Centred both ways, shown or being typed in.
    let layout = egui::Layout::centered_and_justified(egui::Direction::TopDown);
    ui.allocate_ui_with_layout(egui::vec2(width, 32.0), layout, |ui| {
        let style = ui.style_mut();
        style.spacing.interact_size = egui::vec2(width, 32.0);
        style.spacing.button_padding = egui::vec2(14.0, 0.0);
        let v = &mut style.visuals;
        v.text_edit_bg_color = Some(well);
        v.selection.stroke = egui::Stroke::new(1.0_f32, crate::theme::selection_outline());
        // Explicit: the Light theme's widget text is white (for its blue
        // buttons).
        v.override_text_color = Some(TEXT());
        for (w, edge) in [(&mut v.widgets.inactive, rest), (&mut v.widgets.hovered, hot), (&mut v.widgets.active, hot)] {
            w.bg_fill = well;
            w.weak_bg_fill = well;
            w.bg_stroke = egui::Stroke::new(1.0_f32, edge);
            w.fg_stroke.color = TEXT();
            w.corner_radius = egui::CornerRadius::same(16);
            w.expansion = 0.0;
        }
        ui.add(value)
    })
    .inner
}

/// Find Issues' folder field and list: sunk below the cards (darker in dark
/// themes, greyer in light ones).
pub(crate) fn well_fill() -> egui::Color32 {
    // Under Liquid Glass the Settings window's wells (text boxes, dropdowns,
    // lists) take the downloader's text-box colour instead.
    if liquid_main() {
        PANEL()
    } else if crate::theme::is_light() {
        FLOAT().lerp_to_gamma(TEXT(), 0.07)
    } else {
        FLOAT().lerp_to_gamma(egui::Color32::BLACK, 0.28)
    }
}

thread_local! {
    /// The Settings window is being drawn: [`section`], [`card`], [`row`],
    /// [`row_sep`], [`hint`] and [`side_tab`] take the Find Issues look
    /// (src/scan.rs). The other popups that use them keep theirs.
    static FRESH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn fresh() -> bool {
    FRESH.get()
}

thread_local! {
    /// The main Settings window (not Create Backup) is being drawn.
    static MAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Draw what follows with the main Settings window's look (Find Issues'
/// cards and, under Liquid Glass, glass cards and wells) until
/// [`end_main_look`]. For AI Settings under Liquid Glass.
pub(crate) fn begin_main_look() {
    FRESH.set(true);
    MAIN.set(true);
}

/// Ends [`begin_main_look`].
pub(crate) fn end_main_look() {
    FRESH.set(false);
    MAIN.set(false);
}

/// The main Settings window, under Liquid Glass.
fn liquid_main() -> bool {
    MAIN.get() && crate::theme::liquid_markers().is_some()
}

/// Draw `f` with the Find Issues look, as the Settings window is (for other
/// popups in that style: Create Backup).
pub(crate) fn fresh_look<R>(f: impl FnOnce() -> R) -> R {
    let was = FRESH.replace(true);
    // Under Liquid Glass, also the main window's glass cards and wells.
    let was_main = MAIN.replace(crate::theme::liquid_markers().is_some());
    let out = f();
    FRESH.set(was);
    MAIN.set(was_main);
    out
}

/// Ubuntu Medium — the app's real bold face (`strong()` only brightens).
pub(crate) fn bold(size: f32) -> egui::FontId {
    egui::FontId::new(size, egui::FontFamily::Name("bold".into()))
}

/// Find Issues' cards: the window's colour lifted a little toward the text
/// colour (lighter in dark themes, a touch greyer in light ones).
fn card_fill() -> egui::Color32 {
    // Under Liquid Glass, the Settings window's cards are glass like the
    // downloader's (PANEL is what Liquid Glass frosts).
    if liquid_main() {
        PANEL()
    } else {
        FLOAT().lerp_to_gamma(TEXT(), 0.035)
    }
}

/// Find Issues' card outlines and dividers.
pub(crate) fn hairline() -> egui::Color32 {
    TEXT().gamma_multiply(0.08)
}

/// The Settings (and AI Settings) window's content size for a screen of
/// `screen`: 530 × up to 540, but never bigger than the screen — at a large
/// interface size on a small display the old 320-point minimum ran the
/// window off the bottom of the screen.
pub(crate) fn settings_window_size(screen: egui::Rect) -> (f32, f32) {
    // The frame's 18-point margins plus a little room on each side.
    let room = |side: f32| (side - 48.0).max(200.0);
    let w = 530.0_f32.min(room(screen.width()));
    let h = (screen.height() - 160.0).clamp(320.0, 540.0).min(room(screen.height()));
    (w, h)
}

/// A themed frame for the settings window body (matches the Civitai / Backup
/// popups: rounded-16 card with a soft drop shadow), filled with [`FLOAT`]
/// (see-through glass in the Glass themes).
pub(crate) fn window_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(FLOAT())
        .corner_radius(egui::CornerRadius::same(16))
        .inner_margin(egui::Margin::same(18))
        .stroke(egui::Stroke::new(1.0_f32, EDGE()))
        .shadow(egui::epaint::Shadow {
            offset: [0, 6],
            blur: 20,
            spread: 0,
            color: egui::Color32::from_black_alpha(150),
        })
}

/// The Settings window's frame, as Find Issues has it: rounder, a softer,
/// deeper shadow and a hairline edge. Same margins as [`window_frame`], so
/// [`settings_window_size`] holds.
pub(crate) fn fresh_window_frame() -> egui::Frame {
    window_frame()
        .corner_radius(egui::CornerRadius::same(24))
        .stroke(egui::Stroke::new(1.0_f32, hairline()))
        .shadow(egui::epaint::Shadow { offset: [0, 8], blur: 28, spread: 0, color: egui::Color32::from_black_alpha(150) })
}

// ---------------------------------------------------------------------------
// Dropdowns: a pill that opens a rounded list under it
// ---------------------------------------------------------------------------

/// The pill a dropdown shows when closed (wide enough for the longest
/// option, inside a row's control column).
const DROP_W: f32 = 176.0;
const DROP_H: f32 = 34.0;
/// A list with more to show than names (the Layout list's lines, notes) is
/// wider than its pill; it opens leftward, under the row's description.
const WIDE_LIST_W: f32 = 214.0;

/// Which little diagram a [`layout_dropdown`] option shows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LayoutIcon {
    /// Three columns: browser, viewer, tags.
    Panels,
    /// A grid of tiles.
    Gallery,
}

/// The Layout picker: a pill showing the current layout with an outline of
/// it, opening a list where each layout has a small diagram, its name and a
/// line on what it is. True when the choice changed.
pub(crate) fn layout_dropdown<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    id_salt: &str,
    current: &mut T,
    options: &[(T, LayoutIcon, &str, &str)], // (value, diagram, name, line)
) -> bool {
    let Some(&(_, icon, title, _)) = options.iter().find(|o| o.0 == *current).or(options.first()) else {
        return false;
    };
    let id = egui::Id::new(("settings_dropdown", id_salt));
    let resp = dropdown_pill(ui, id, DROP_W, |p, rect, ink| {
        let glyph = egui::Rect::from_center_size(egui::pos2(rect.left() + 21.0, rect.center().y), egui::vec2(15.0, 12.0));
        paint_layout_glyph(p, glyph, icon, ink);
        p.text(
            egui::pos2(rect.left() + 37.0, rect.center().y),
            egui::Align2::LEFT_CENTER,
            title,
            egui::FontId::proportional(13.0),
            TEXT(),
        );
    });

    let mut changed = false;
    dropdown_list(&resp, id, WIDE_LIST_W, |ui| {
        for &(value, icon, title, line) in options {
            let selected = *current == value;
            let (rect, item) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 44.0), egui::Sense::click());
            let item = item.on_hover_cursor(egui::CursorIcon::PointingHand);
            if ui.is_rect_visible(rect) {
                let p = ui.painter();
                paint_option_card(p, rect, 11, selected, item.hovered());
                let badge = egui::Rect::from_center_size(egui::pos2(rect.left() + 24.0, rect.center().y), egui::vec2(30.0, 22.0));
                paint_layout_badge(p, badge, icon, selected);
                let x = rect.left() + 48.0;
                let title_ink = if selected { TEXT() } else { TEXT().gamma_multiply(0.9) };
                p.text(egui::pos2(x, rect.top() + 15.0), egui::Align2::LEFT_CENTER, title, bold(12.5), title_ink);
                p.text(
                    egui::pos2(x, rect.top() + 30.5),
                    egui::Align2::LEFT_CENTER,
                    line,
                    egui::FontId::proportional(11.0),
                    MUTED(),
                );
                if selected {
                    paint_checkmark(p, egui::pos2(rect.right() - 16.0, rect.center().y), drop_accent_ink());
                }
            }
            if item.clicked() {
                changed |= *current != value;
                *current = value;
                ui.close();
            }
        }
    });
    changed
}

/// A dropdown in the same style for a plain list ("Interface size", "Colour
/// theme"). An option's colour, when it has one, shows as a dot before its
/// name; its note ("280 tokens"), when it has one, shows muted at the end of
/// its row in the list, while the pill shows just the name. True when the
/// choice changed.
pub(crate) fn pill_dropdown<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    id_salt: &str,
    current: &mut T,
    options: &[(T, &str, Option<egui::Color32>, Option<&str>)], // (value, name, dot, note)
) -> bool {
    let Some(&(_, label, dot, _)) = options.iter().find(|o| o.0 == *current).or(options.first()) else {
        return false;
    };
    let id = egui::Id::new(("settings_dropdown", id_salt));
    let resp = dropdown_pill(ui, id, DROP_W, |p, rect, _| {
        let mut x = rect.left() + 15.0;
        if let Some(c) = dot {
            paint_dot(p, egui::pos2(rect.left() + 19.0, rect.center().y), c);
            x = rect.left() + 32.0;
        }
        p.text(egui::pos2(x, rect.center().y), egui::Align2::LEFT_CENTER, label, egui::FontId::proportional(13.0), TEXT());
    });

    let mut changed = false;
    let width = if options.iter().any(|o| o.3.is_some()) { WIDE_LIST_W } else { DROP_W };
    dropdown_list(&resp, id, width, |ui| {
        for &(value, label, dot, note) in options {
            let item = dropdown_option(ui, label, dot, note, *current == value);
            if item.clicked() {
                changed |= *current != value;
                *current = value;
                ui.close();
            }
        }
    });
    changed
}

/// A dropdown in the Settings look for lists of any kind: a pill `width`
/// wide (`f32::INFINITY`: all there is) showing `label`, opening a list that
/// `add` fills, usually with [`dropdown_option`]s (close it with
/// `ui.close()` on a pick).
pub(crate) fn pill_combo(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash,
    width: f32,
    label: &str,
    add: impl FnOnce(&mut egui::Ui),
) -> egui::Response {
    let id = egui::Id::new(("settings_dropdown", id_salt));
    let w = if width.is_finite() { width } else { ui.available_width() };
    let font = face_around(ui, 13.0);
    let resp = dropdown_pill(ui, id, w, |p, rect, _| {
        let text = p.layout_no_wrap(label.to_owned(), font, TEXT());
        // Clipped short of the chevron.
        let clip = egui::Rect::from_min_max(rect.min, egui::pos2(rect.right() - 30.0, rect.bottom()));
        p.with_clip_rect(clip.intersect(p.clip_rect()))
            .galley(egui::pos2(rect.left() + 15.0, rect.center().y - text.size().y / 2.0), text, TEXT());
    });
    dropdown_list(&resp, id, w.max(140.0), add);
    resp
}

/// [`pill_combo`] over `(value, name)` choices. True when the choice changed.
pub(crate) fn pill_choice<T: PartialEq + Clone>(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash,
    width: f32,
    current: &mut T,
    options: &[(T, &str)],
) -> bool {
    let label = options.iter().find(|o| o.0 == *current).or(options.first()).map_or("", |o| o.1);
    let mut changed = false;
    pill_combo(ui, id_salt, width, label, |ui| {
        for (value, name) in options {
            if dropdown_option(ui, name, None, None, *current == *value).clicked() {
                changed |= *current != *value;
                *current = value.clone();
                ui.close();
            }
        }
    });
    changed
}

/// The closed dropdown: a sunk pill (the pill text fields' well) with
/// `content` painted inside and a chevron that turns up while it's open, the
/// pill then ringed in the accent colour with a soft halo. `content` gets
/// the colour for icons (the accent while open).
fn dropdown_pill(
    ui: &mut egui::Ui,
    id: egui::Id,
    width: f32,
    content: impl FnOnce(&egui::Painter, egui::Rect, egui::Color32),
) -> egui::Response {
    let open = egui::Popup::is_id_open(ui.ctx(), id);
    let t = ui.ctx().animate_bool(id.with("chevron"), open);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, DROP_H), egui::Sense::click());
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let r = DROP_H / 2.0;
        let hot = resp.hovered() || resp.has_focus();
        if t > 0.01 {
            p.rect_stroke(rect, r, egui::Stroke::new(3.0 * t, drop_accent().gamma_multiply(0.18 * t)), egui::StrokeKind::Outside);
        }
        // Under Liquid Glass every dropdown is glass, as the main Settings
        // window's are.
        let well = if crate::theme::liquid_markers().is_some() { PANEL() } else { well_fill() };
        let (well, rest) = window_box(ui).unwrap_or((well, hairline()));
        let fill = if open {
            sunk_deeper(well)
        } else if hot {
            well.lerp_to_gamma(TEXT(), 0.04)
        } else {
            well
        };
        let edge = if open {
            drop_accent_ink().gamma_multiply(0.65)
        } else if hot {
            hot_edge(ui)
        } else {
            rest
        };
        p.rect_filled(rect, r, fill);
        p.rect_stroke(rect, r, egui::Stroke::new(1.0_f32, edge), egui::StrokeKind::Inside);
        let ink = if open { drop_accent_ink() } else { MUTED() };
        content(p, rect, ink);
        paint_chevron(p, egui::pos2(rect.right() - 17.0, rect.center().y), t, ink);
    }
    resp
}

/// The ring an open dropdown wears, for a picker that paints itself (Text to
/// Image's bars): the accent edge and its soft halo, `t` of the way in.
pub(crate) fn paint_open_ring(p: &egui::Painter, rect: egui::Rect, radius: f32, t: f32) {
    if t <= 0.01 {
        return;
    }
    p.rect_stroke(rect, radius, egui::Stroke::new(3.0 * t, drop_accent().gamma_multiply(0.18 * t)), egui::StrokeKind::Outside);
    p.rect_stroke(rect, radius, egui::Stroke::new(1.0_f32, drop_accent_ink().gamma_multiply(0.65 * t)), egui::StrokeKind::Inside);
}

/// The open list: a rounded panel under the pill's right end, its options
/// `width` wide; a click outside closes it.
pub(crate) fn dropdown_list(resp: &egui::Response, id: egui::Id, width: f32, add: impl FnOnce(&mut egui::Ui)) {
    egui::Popup::menu(resp)
        .id(id)
        .align(egui::RectAlign::BOTTOM_END)
        .gap(6.0)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .frame(dropdown_frame())
        .show(|ui| {
            ui.set_width(width);
            ui.spacing_mut().item_spacing.y = 3.0;
            add(ui);
        });
}

/// The open list's rounded panel (also for menus in this style that open
/// from an icon: the right panel's view menu).
pub(crate) fn dropdown_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(popover_fill())
        .corner_radius(egui::CornerRadius::same(16))
        .inner_margin(egui::Margin::same(6))
        .stroke(egui::Stroke::new(1.0_f32, TEXT().gamma_multiply(0.1)))
        .shadow(egui::epaint::Shadow { offset: [0, 12], blur: 32, spread: 0, color: egui::Color32::from_black_alpha(150) })
}

/// One row of a dropdown list: an optional colour dot, the name, an
/// optional muted note at the end, and a tick on the chosen one.
pub(crate) fn dropdown_option(
    ui: &mut egui::Ui,
    label: &str,
    dot: Option<egui::Color32>,
    note: Option<&str>,
    selected: bool,
) -> egui::Response {
    let (rect, item) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 32.0), egui::Sense::click());
    let mut item = item.on_hover_cursor(egui::CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        paint_option_card(p, rect, 10, selected, item.hovered());
        let mut x = rect.left() + 11.0;
        if let Some(c) = dot {
            paint_dot(p, egui::pos2(rect.left() + 15.0, rect.center().y), c);
            x = rect.left() + 27.0;
        }
        let ink = if selected { TEXT() } else { TEXT().gamma_multiply(0.88) };
        // The name stops short of the note, of the tick, or of the row's
        // end: a long one (a checkpoint's file name) ran out of the list's
        // side.
        let mut name_end = rect.right() - if selected { 30.0 } else { 11.0 };
        if let Some(note) = note {
            let note = p.layout_no_wrap(note.to_string(), egui::FontId::proportional(11.5), MUTED());
            let size = note.size();
            let note_x = rect.right() - 30.0 - size.x;
            p.galley(egui::pos2(note_x, rect.center().y - size.y / 2.0), note, MUTED());
            name_end = note_x - 8.0;
        }
        let mut job = egui::text::LayoutJob::simple_singleline(label.to_string(), egui::FontId::proportional(12.5), ink);
        job.wrap = egui::text::TextWrapping::truncate_at_width((name_end - x).max(0.0));
        let name = p.layout_job(job);
        let cut = name.elided;
        p.galley(egui::pos2(x, rect.center().y - name.size().y / 2.0), name, ink);
        if selected {
            paint_checkmark(p, egui::pos2(rect.right() - 14.0, rect.center().y), drop_accent_ink());
        }
        if cut {
            item = item.on_hover_text(label);
        }
    }
    item
}

/// An option's background: nothing but a white border when it's the chosen
/// one, a faint card under the pointer.
fn paint_option_card(p: &egui::Painter, rect: egui::Rect, radius: u8, selected: bool, hovered: bool) {
    let r = egui::CornerRadius::same(radius);
    if selected {
        p.rect_stroke(rect, r, egui::Stroke::new(1.2_f32, drop_accent().gamma_multiply(0.9)), egui::StrokeKind::Inside);
    } else if hovered {
        p.rect_filled(rect, r, TEXT().gamma_multiply(0.05));
    }
}

/// A theme's colour dot, ringed so a dark one shows on a dark list.
fn paint_dot(p: &egui::Painter, c: egui::Pos2, colour: egui::Color32) {
    p.circle_filled(c, 4.5, colour);
    p.circle_stroke(c, 4.5, egui::Stroke::new(1.0_f32, TEXT().gamma_multiply(0.25)));
}

/// The 30 × 22 layout preview in the Layout list.
fn paint_layout_badge(p: &egui::Painter, rect: egui::Rect, kind: LayoutIcon, selected: bool) {
    let (bg, edge) = if selected {
        (drop_accent().gamma_multiply(0.22), drop_accent_ink().gamma_multiply(0.45))
    } else if crate::theme::is_light() {
        (TEXT().gamma_multiply(0.06), hairline())
    } else {
        (egui::Color32::from_black_alpha(95), hairline())
    };
    let r6 = egui::CornerRadius::same(6);
    p.rect_filled(rect, r6, bg);
    p.rect_stroke(rect, r6, egui::Stroke::new(1.0_f32, edge), egui::StrokeKind::Inside);

    let inner = rect.shrink2(egui::vec2(5.0, 4.0));
    let (main, side) = if selected {
        (drop_accent_ink(), drop_accent().gamma_multiply(0.85))
    } else {
        (MUTED(), MUTED().gamma_multiply(0.65))
    };
    let r1 = egui::CornerRadius::same(1);
    match kind {
        LayoutIcon::Panels => {
            // Browser · viewer · tags.
            let left = egui::Rect::from_min_size(inner.min, egui::vec2(4.0, inner.height()));
            let mid = egui::Rect::from_min_size(
                egui::pos2(inner.left() + 5.5, inner.top()),
                egui::vec2(inner.width() - 11.0, inner.height()),
            );
            let right = egui::Rect::from_min_size(egui::pos2(inner.right() - 4.0, inner.top()), egui::vec2(4.0, inner.height()));
            p.rect_filled(left, r1, side);
            p.rect_filled(mid, r1, main);
            p.rect_filled(right, r1, side);
        }
        LayoutIcon::Gallery => {
            // Three by two tiles.
            let gap = 1.5;
            let w = (inner.width() - gap * 2.0) / 3.0;
            let h = (inner.height() - gap) / 2.0;
            for row in 0..2 {
                for col in 0..3 {
                    let at = egui::pos2(inner.left() + col as f32 * (w + gap), inner.top() + row as f32 * (h + gap));
                    p.rect_filled(egui::Rect::from_min_size(at, egui::vec2(w, h)), r1, main);
                }
            }
        }
    }
}

/// The 15 × 12 outline of the current layout, in the closed pill.
fn paint_layout_glyph(p: &egui::Painter, rect: egui::Rect, kind: LayoutIcon, colour: egui::Color32) {
    let stroke = egui::Stroke::new(1.3_f32, colour);
    p.rect_stroke(rect, egui::CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
    match kind {
        LayoutIcon::Panels => {
            for x in [rect.left() + rect.width() * 0.28, rect.right() - rect.width() * 0.28] {
                p.line_segment([egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())], stroke);
            }
        }
        LayoutIcon::Gallery => {
            let c = rect.center();
            p.line_segment([egui::pos2(c.x, rect.top()), egui::pos2(c.x, rect.bottom())], stroke);
            p.line_segment([egui::pos2(rect.left(), c.y), egui::pos2(rect.right(), c.y)], stroke);
        }
    }
}

/// A chevron that turns from pointing down (`t` = 0, closed) to up (1, open).
pub(crate) fn paint_chevron(p: &egui::Painter, c: egui::Pos2, t: f32, colour: egui::Color32) {
    let dy = 2.2 * (1.0 - 2.0 * t);
    let stroke = egui::Stroke::new(1.6_f32, colour);
    let mid = egui::pos2(c.x, c.y + dy);
    p.line_segment([egui::pos2(c.x - 4.0, c.y - dy), mid], stroke);
    p.line_segment([mid, egui::pos2(c.x + 4.0, c.y - dy)], stroke);
}

/// A chevron pointing right (`way` = 1, on to a page) or left (-1, back).
fn paint_side_chevron(p: &egui::Painter, c: egui::Pos2, way: f32, colour: egui::Color32) {
    let stroke = egui::Stroke::new(1.8_f32, colour);
    let tip = egui::pos2(c.x + 2.5 * way, c.y);
    p.line_segment([egui::pos2(c.x - 2.5 * way, c.y - 5.0), tip], stroke);
    p.line_segment([tip, egui::pos2(c.x - 2.5 * way, c.y + 5.0)], stroke);
}

/// The chosen option's tick.
fn paint_checkmark(p: &egui::Painter, c: egui::Pos2, colour: egui::Color32) {
    let stroke = egui::Stroke::new(1.8_f32, colour);
    let (a, b, d) = (egui::pos2(c.x - 4.5, c.y + 0.2), egui::pos2(c.x - 1.2, c.y + 3.4), egui::pos2(c.x + 4.8, c.y - 3.2));
    p.line_segment([a, b], stroke);
    p.line_segment([b, d], stroke);
}

/// The dropdowns' mark for "chosen" and "open": white, not the theme's
/// accent (the text colour in light themes, where white wouldn't show).
fn drop_accent() -> egui::Color32 {
    if crate::theme::is_light() { TEXT() } else { egui::Color32::WHITE }
}

/// The same, for ticks, icons and edges.
fn drop_accent_ink() -> egui::Color32 {
    drop_accent()
}

/// The open list's panel: a little below the window in dark themes, the
/// window's own white in light ones — and in Liquid Glass, glass like it.
fn popover_fill() -> egui::Color32 {
    let glass = crate::liquid_glass::active();
    if glass || crate::theme::is_light() { FLOAT() } else { FLOAT().lerp_to_gamma(egui::Color32::BLACK, 0.18) }
}

/// The pill while its list is open: sunk a little deeper.
fn sunk_deeper(c: egui::Color32) -> egui::Color32 {
    if crate::theme::is_light() { c.lerp_to_gamma(TEXT(), 0.04) } else { c.lerp_to_gamma(egui::Color32::BLACK, 0.15) }
}

#[cfg(test)]
mod tests {
    use super::settings_window_size;
    use eframe::egui;

    /// The boxes to type in stand out from their card in a window of its own,
    /// lighter and outlined; on the side panels they keep their sunk look.
    #[test]
    fn boxes_in_windows_are_lifted_and_the_panels_are_left_alone() {
        use super::{pill_choice, pill_field, pill_number, well_box, well_fill, window_box};
        use crate::emoji::TextEdit;

        fn boxes(ui: &mut egui::Ui) {
            ui.set_max_width(300.0);
            let (mut line, mut lines, mut port) = (String::new(), String::new(), 21);
            pill_field(ui, 200.0, TextEdit::singleline(&mut line));
            well_box(ui, TextEdit::multiline(&mut lines));
            pill_number(ui, 90.0, egui::DragValue::new(&mut port));
            pill_choice(ui, "a_box", 150.0, &mut 0, &[(0, "One")]);
        }
        /// The fill and outline of every box painted.
        fn looks(shape: &egui::Shape, found: &mut Vec<(egui::Color32, egui::Color32)>) {
            match shape {
                egui::Shape::Rect(r) if r.rect.height() > 25.0 => found.push((r.fill, r.stroke.color)),
                egui::Shape::Vec(shapes) => shapes.iter().for_each(|s| looks(s, found)),
                _ => {}
            }
        }
        // (`false`: on the panel, `true`: in a window. The look they should have.)
        type Scene = (bool, Option<(egui::Color32, egui::Color32)>);
        let mut rig = crate::slider::rig::Rig::new((false, None), |ui: &mut egui::Ui, s: &mut Scene| {
            if s.0 {
                egui::Window::new("w").title_bar(false).frame(egui::Frame::NONE).show(ui.ctx(), |ui| {
                    s.1 = window_box(ui);
                    boxes(ui);
                });
            } else {
                s.1 = window_box(ui);
                boxes(ui);
            }
        });
        for window in [false, true] {
            rig.state.0 = window;
            rig.idle();
            let mut found = vec![];
            rig.shapes.iter().for_each(|c| looks(&c.shape, &mut found));
            assert_eq!(rig.state.1.is_some(), window);
            let fill = rig.state.1.map_or(well_fill(), |(fill, _)| fill);
            assert_eq!(found.iter().filter(|(f, _)| *f == fill).count(), 4, "in a window: {window}, {found:?}");
            if let Some((fill, edge)) = rig.state.1 {
                assert!(found.iter().filter(|(_, e)| *e == edge).count() >= 4, "outlined: {found:?}");
                // Under Liquid Glass it's painted as it is, not swapped for
                // glass (which doesn't show on a card).
                assert!(fill.a() < 70);
            }
        }
    }

    /// The Settings window (plus its 36-point frame) always fits the screen;
    /// on a normal one it keeps its 530 × 540 size.
    #[test]
    fn settings_window_fits_the_screen() {
        let screen = |w: f32, h: f32| egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(w, h));
        assert_eq!(settings_window_size(screen(1600.0, 900.0)), (530.0, 540.0));
        // 1366 × 768 at 250%: 546 × 307 points.
        let (w, h) = settings_window_size(screen(546.4, 307.2));
        assert!(w + 36.0 <= 546.4 && h + 36.0 <= 307.2, "{w} × {h}");
    }

    /// `toggle_row` keeps descriptions much wider than `row` (only reserving
    /// room for the switch) and clicking its switch flips the value.
    #[test]
    fn toggle_row_gives_descriptions_room_and_toggles() {
        use crate::slider::rig::Rig;

        struct State {
            on: bool,
            switch_rect: egui::Rect,
            desc_rect: egui::Rect,
        }
        const DESC: &str = "Watch the open folder so newly saved images appear automatically.";
        fn scene(ui: &mut egui::Ui, s: &mut State) {
            ui.set_width(460.0);
            s.switch_rect = super::toggle_row(ui, "Live file updates", Some(DESC), &mut s.on).rect;
        }
        let mut rig = Rig::new(
            State { on: false, switch_rect: egui::Rect::NOTHING, desc_rect: egui::Rect::NOTHING },
            scene,
        );
        rig.idle();
        let desc = rig.texts(DESC);
        assert_eq!(desc.len(), 1, "description stays on a single line at 460px card width");
        rig.state.desc_rect = desc[0];
        assert!(
            rig.state.desc_rect.right() < rig.state.switch_rect.left(),
            "{:?} overlaps {:?}",
            rig.state.desc_rect,
            rig.state.switch_rect
        );
        rig.click(rig.state.switch_rect.center());
        rig.idle();
        assert!(rig.state.on);
    }

    /// Advanced settings is a row at the end of Files & Safety that opens a
    /// page: the switch and what it does are there, and Back leads to General
    /// as it was left.
    #[test]
    fn advanced_settings_is_a_page_of_its_own() {
        use super::{Settings, SettingsTab};
        use crate::similar::{Have, Pick};
        use crate::slider::rig::Rig;

        struct Window {
            settings: Settings,
            update: crate::update::UpdateState,
            ftp: crate::ftp::FtpState,
            llm: crate::llm::LlmState,
            link: crate::link::LinkState,
            train: crate::train::TrainState,
            fonts: bool,
        }
        fn scene(ui: &mut egui::Ui, w: &mut Window) {
            if w.fonts {
                let (s, train) = (&mut w.settings, &mut w.train);
                super::show(ui.ctx(), s, &mut w.update, &mut w.ftp, &mut w.llm, &mut w.link, train, None);
            }
        }
        let mut rig = Rig::new(
            Window {
                settings: Settings { open: true, ..Default::default() },
                update: Default::default(),
                ftp: Default::default(),
                llm: Default::default(),
                link: crate::link::LinkState::new(egui::Context::default()),
                train: crate::train::TrainState::new(),
                fonts: false,
            },
            scene,
        );
        rig.state.settings.similar_downloads.pretend = Some([Have::Here, Have::No]);
        crate::install_fallback_fonts(&rig.ctx);
        rig.state.fonts = true;
        rig.screen = egui::vec2(900.0, 700.0);
        rig.idle();

        // Down to it with the wheel.
        for _ in 0..40 {
            rig.frame(vec![
                egui::Event::PointerMoved(egui::pos2(560.0, 400.0)),
                egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: egui::vec2(0.0, -200.0),
                    phase: egui::TouchPhase::Move,
                    modifiers: egui::Modifiers::NONE,
                },
            ]);
        }
        rig.idle();
        let row = rig.texts("Advanced settings");
        assert_eq!(row.len(), 1);
        assert!(row[0].top() > rig.texts("Adult-content confirmation")[0].bottom(), "after everything in the section");
        assert!(row[0].bottom() < rig.texts("ABOUT")[0].top());
        assert_eq!(rig.texts("Off").len(), 1);

        // The row has no switch: a click where the others have theirs opens it.
        let at = egui::pos2(rig.texts("Off")[0].center().x, row[0].center().y);
        // There first: moving while pressing would drag the page along.
        rig.frame(vec![egui::Event::PointerMoved(at)]);
        rig.click(at);
        rig.idle();
        assert!(rig.state.settings.tab == SettingsTab::Advanced && !rig.state.settings.advanced_tools);
        for text in ["WHAT YOU GET", "Turn videos into images", "Find similar images", "See how an image was made"] {
            assert_eq!(rig.texts(text).len(), 1, "{text}");
        }
        // The title, and the switch's own row under it.
        let title = rig.texts("Advanced settings");
        assert_eq!(title.len(), 2);
        let general = rig.texts("General");
        assert_eq!(general.len(), 1, "still in the sidebar");
        let edge = rig.texts("Turn videos into images")[0];
        assert!(edge.left() > title[1].left(), "beside its icon");

        rig.click(egui::pos2(700.0 - 18.0, title[1].center().y + 8.0));
        rig.idle();
        assert!(rig.state.settings.advanced_tools, "switched on");

        // The models for similar images, further down: CLIP is here and in
        // use; DINOv2 is downloaded, then used, then both together.
        for _ in 0..20 {
            rig.frame(vec![
                egui::Event::PointerMoved(egui::pos2(560.0, 400.0)),
                egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: egui::vec2(0.0, -200.0),
                    phase: egui::TouchPhase::Move,
                    modifiers: egui::Modifiers::NONE,
                },
            ]);
        }
        rig.idle();
        // The `i`th of the `of` buttons that say `text`.
        let click = |rig: &mut Rig<Window>, text: &str, i: usize, of: usize| {
            let found = rig.texts(text);
            assert_eq!(found.len(), of, "{text}");
            assert!(found.iter().all(|b| b.bottom() < 620.0 && b.right() < 700.0), "{text} is in the window: {found:?}");
            rig.frame(vec![egui::Event::PointerMoved(found[i].center())]);
            rig.click(found[i].center());
            rig.idle();
        };
        let both = |size: &str| {
            format!(
                "{size} · CLIP and DINOv2 together, for slightly better matches. Takes 3–4× as long as CLIP the first \
                 time in a folder."
            )
        };
        assert!(rig.texts("Active")[0].center().y < rig.texts("Download")[0].center().y);
        assert_eq!(rig.texts(&both("347 MB more")).len(), 1);
        click(&mut rig, "Download", 0, 2);
        assert_eq!(rig.texts("0%").len(), 2, "both wait for it");
        assert_eq!(rig.state.settings.similar_model, Pick::Clip, "still in use meanwhile");
        rig.state.settings.similar_downloads.pretend = Some([Have::Here, Have::Here]);
        rig.idle();
        assert_eq!(rig.texts(&both("699 MB")).len(), 1);
        click(&mut rig, "Use", 0, 2);
        assert_eq!(rig.state.settings.similar_model, Pick::DinoV2);
        assert!(rig.texts("Active")[0].center().y > rig.texts("Use")[0].center().y);
        click(&mut rig, "Use", 1, 2);
        assert_eq!(rig.state.settings.similar_model, Pick::Both);
        assert!(rig.texts("Active")[0].center().y > rig.texts("Use")[1].center().y);
        // With neither here, the one downloaded is the one to use.
        for (i, pick) in [(1, Pick::DinoV2), (2, Pick::Both)] {
            rig.state.settings.similar_downloads.pretend = Some([Have::No, Have::No]);
            rig.state.settings.similar_model = Pick::Clip;
            rig.idle();
            click(&mut rig, "Download", i, 3);
            assert_eq!(rig.state.settings.similar_model, pick);
        }
        assert_eq!(rig.texts("0%").len(), 3, "the two of them");
        rig.state.settings.similar_model = Pick::Clip;
        rig.state.settings.similar_downloads.pretend = Some([Have::Getting(3), Have::Failed("no connection".into())]);
        rig.idle();
        click(&mut rig, "Download", 0, 1);
        assert_eq!(rig.state.settings.similar_model, Pick::Clip, "it's on its way");
        let saved = serde_json::to_value(&rig.state.settings).unwrap();
        assert_eq!(saved["similar_model"], "Clip");
        assert!(saved.get("similar_downloads").is_none());

        rig.click(egui::pos2(title[0].left() - 26.0, title[0].top() + 14.0));
        rig.idle();
        assert!(rig.state.settings.tab == SettingsTab::General && rig.state.settings.open);
        assert_eq!(rig.texts("Advanced settings"), row, "back where General was left");
        assert_eq!(rig.texts("On").len(), 1);

        // General in the sidebar leads back too.
        rig.click(row[0].center());
        rig.idle();
        assert!(rig.state.settings.tab == SettingsTab::Advanced);
        rig.click(general[0].center());
        rig.idle();
        assert!(rig.state.settings.tab == SettingsTab::General);
    }

    /// Liquid Glass is saved as Glass plus a flag: a build that doesn't
    /// know it still loads the settings (in Glass) instead of failing on the
    /// name and starting over, and this one gets Liquid Glass back. Every
    /// other theme is saved as itself.
    #[test]
    fn liquid_glass_is_saved_so_older_builds_still_load() {
        use super::{Settings, Theme};
        // Settings as an older build reads them: no Liquid Glass.
        #[derive(serde::Deserialize, Default)]
        #[serde(default)]
        struct Older {
            theme: OlderTheme,
        }
        #[allow(dead_code)]
        #[derive(serde::Deserialize, Default, PartialEq, Debug)]
        enum OlderTheme {
            #[default]
            Dark,
            Light,
            Space,
            Aurora,
            Glass,
        }
        // Saved the app's way: eframe's storage, in RON.
        #[derive(Default)]
        struct Memory(std::collections::HashMap<String, String>);
        impl eframe::Storage for Memory {
            fn get_string(&self, key: &str) -> Option<String> {
                self.0.get(key).cloned()
            }
            fn set_string(&mut self, key: &str, value: String) {
                self.0.insert(key.to_owned(), value);
            }
            fn flush(&mut self) {}
        }
        let save = |theme| {
            let mut s = Settings { theme, ..Settings::default() };
            let mut storage = Memory::default();
            eframe::set_value(&mut storage, super::STORAGE_KEY, s.for_saving());
            storage
        };
        let older = eframe::get_value::<Older>(&save(Theme::LiquidGlass), super::STORAGE_KEY);
        assert_eq!(older.map(|o| o.theme), Some(OlderTheme::Glass));
        for theme in [Theme::Dark, Theme::Light, Theme::Space, Theme::Aurora, Theme::Glass, Theme::LiquidGlass] {
            let back = eframe::get_value::<Settings>(&save(theme), super::STORAGE_KEY).map(Settings::loaded);
            assert_eq!(back.map(|s| s.theme), Some(theme));
        }
    }

    /// The black hole is saved as the starfield plus a flag, for the same
    /// reason: a build that doesn't know it finds a backdrop it does.
    #[test]
    fn the_black_hole_is_saved_so_older_builds_still_load() {
        use super::{Backdrop, Settings};
        let all = [Backdrop::Solid, Backdrop::Starfield, Backdrop::Aurora, Backdrop::BlackHole, Backdrop::Flow];
        for glass in all {
            for liquid in all {
                let mut s = Settings { glass_backdrop: glass, liquid_backdrop: liquid, ..Settings::default() };
                let saved = serde_json::to_string(s.for_saving()).unwrap();
                assert!(!saved.contains("BlackHole"), "{saved}");
                let back = serde_json::from_str::<Settings>(&saved).unwrap().loaded();
                assert_eq!((back.glass_backdrop, back.liquid_backdrop), (glass, liquid));
                // Saved again by a build that drops what it doesn't know.
                let mut older: serde_json::Value = serde_json::from_str(&saved).unwrap();
                let fields = older.as_object_mut().unwrap();
                assert!(fields.remove("glass_black_hole").is_some() && fields.remove("liquid_black_hole").is_some());
                let back = serde_json::from_value::<Settings>(older).unwrap().loaded();
                let known = |b| if b == Backdrop::BlackHole { Backdrop::Starfield } else { b };
                assert_eq!((back.glass_backdrop, back.liquid_backdrop), (known(glass), known(liquid)));
            }
        }
    }

    /// A row's lone label centres on a control taller than it (a slider) —
    /// also when another card has a row with the same label beside a control
    /// of another height — and the repaints that takes stop.
    #[test]
    fn row_labels_centre_on_their_controls_and_settle() {
        use crate::slider::{PillSlider, rig::Rig};

        struct Rows {
            value: f32,
            on: bool,
            slider: egui::Rect,
            check: egui::Rect,
        }
        fn scene(ui: &mut egui::Ui, s: &mut Rows) {
            ui.set_width(520.0);
            for card in 0..2 {
                egui::Frame::new().show(ui, |ui| {
                    super::row(ui, "Size", None, |ui| {
                        if card == 0 {
                            s.slider = ui.add(PillSlider::new(&mut s.value, 0.0..=10.0)).rect;
                        } else {
                            s.check = ui.checkbox(&mut s.on, "").rect;
                        }
                    });
                });
            }
        }
        let none = egui::Rect::NOTHING;
        let mut rig = Rig::new(Rows { value: 0.0, on: false, slider: none, check: none }, scene);
        rig.idle();
        assert!(!rig.repaint, "settled");
        let labels = rig.texts("Size");
        assert_eq!(labels.len(), 2);
        for (label, control) in labels.iter().zip([rig.state.slider, rig.state.check]) {
            assert!((label.center().y - control.center().y).abs() < 1.0, "{label:?} beside {control:?}");
        }
    }

    /// Clicking one of a [`super::segmented`]'s choices picks it, once;
    /// clicking the one already picked changes nothing.
    #[test]
    fn a_segment_click_picks_it() {
        use crate::slider::rig::Rig;
        struct Mode {
            value: u8,
            changes: usize,
            /// The app's fonts are in (it draws in the bold one).
            fonts: bool,
        }
        fn scene(ui: &mut egui::Ui, s: &mut Mode) {
            let options = [(0_u8, "Off"), (1, "Host"), (2, "Receiver")];
            if s.fonts && super::segmented(ui, "mode", &mut s.value, &options, 84.0) {
                s.changes += 1;
            }
        }
        let mut rig = Rig::new(Mode { value: 0, changes: 0, fonts: false }, scene);
        crate::install_fallback_fonts(&rig.ctx);
        rig.state.fonts = true;
        rig.idle();
        let receiver = rig.texts("Receiver")[0].center();
        rig.click(receiver);
        rig.idle();
        assert_eq!((rig.state.value, rig.state.changes), (2, 1));
        rig.click(receiver);
        rig.idle();
        assert_eq!((rig.state.value, rig.state.changes), (2, 1), "already picked");
        let off = rig.texts("Off")[0].center();
        rig.click(off);
        rig.idle();
        assert_eq!((rig.state.value, rig.state.changes), (0, 2));
    }

    /// A dropdown row's name stops short of the note at its end. (A long
    /// one — a checkpoint's file name — ran under the note and out of the
    /// list's side.)
    #[test]
    fn a_long_dropdown_name_stops_at_its_note() {
        use crate::slider::rig::Rig;
        struct Row {
            name: String,
            rect: egui::Rect,
            /// How wide the name is, drawn whole.
            whole: f32,
        }
        fn scene(ui: &mut egui::Ui, s: &mut Row) {
            ui.set_width(260.0);
            s.rect = super::dropdown_option(ui, &s.name, None, Some("6.46 GB"), true).rect;
            let font = egui::FontId::proportional(12.5);
            s.whole = ui.fonts_mut(|f| f.layout_no_wrap(s.name.clone(), font, egui::Color32::WHITE)).mesh_bounds.width();
        }
        let long = "anExampleCheckpoint_withAVeryLongFileName_v12_fp16_pruned.safetensors";
        let mut rig = Rig::new(Row { name: long.into(), rect: egui::Rect::NOTHING, whole: 0.0 }, scene);
        let (name, note, row) = (rig.texts(long)[0], rig.texts("6.46 GB")[0], rig.state.rect);
        assert!(name.width() < rig.state.whole, "cut short");
        assert!(name.right() < note.left(), "{name:?} runs into {note:?}");
        assert!(row.left() <= name.left() && note.right() <= row.right(), "{name:?} and {note:?} in {row:?}");
        // A short one is drawn whole.
        rig.state.name = "Illustrious".into();
        rig.frame(vec![]);
        let name = rig.texts("Illustrious")[0];
        assert!((name.width() - rig.state.whole).abs() < 0.5, "{} wide of {}", name.width(), rig.state.whole);
    }
}
