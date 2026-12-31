//! The right details panel — a side panel for viewing and editing image sidecar metadata.
//! Currently tailored exclusively to support `.txt` sidecars.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Instant, SystemTime};

use eframe::egui;

use crate::theme::*;
use crate::card_frame;
use crate::tag_manager::{TagManagerState, bold};

/// Width of the right details panel.
pub const PANEL_WIDTH: f32 = 420.0;

/// Which view the right panel is showing, chosen from the menu dropdown.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum RightView {
    /// The image details + tag-editing actions (the original view).
    #[default]
    Details,
    /// The Tag Manager settings UI (replaces the details view).
    TagManager,
    /// The Gelbooru downloader UI (replaces the details view).
    Downloader,
    /// The Civitai resource-info UI (replaces the details view).
    Civitai,
    /// The Pixal3D image->3D requirement setup UI. Linux/Windows only — the
    /// variant doesn't exist on macOS so the whole feature is compiled out.
    #[cfg(not(target_os = "macos"))]
    Pixal3D,
    /// The Flux text-to-image generation (ComfyUI) view. NVIDIA-only, like Pixal3D.
    #[cfg(not(target_os = "macos"))]
    Generate,
    /// The Z-Image Turbo generation view (same ComfyUI backend).
    #[cfg(not(target_os = "macos"))]
    ZImage,
    /// The LTX-Video text/image-to-video generation view (same ComfyUI backend).
    #[cfg(not(target_os = "macos"))]
    Ltx,
    /// The Wan 2.2 text/image-to-video generation view (same ComfyUI backend).
    #[cfg(not(target_os = "macos"))]
    Wan,
    /// The MiniMax H3 text/image-to-video generation view (same ComfyUI backend).
    #[cfg(not(target_os = "macos"))]
    MiniMax,
    /// The SDXL Base 1.0 text-to-image generation view (same ComfyUI backend).
    #[cfg(not(target_os = "macos"))]
    Sdxl,
    /// The Anima Base v1.0 text-to-image generation view (same ComfyUI backend).
    #[cfg(not(target_os = "macos"))]
    Anima,
    /// The Krea 2 Turbo text-to-image generation view (same ComfyUI backend).
    #[cfg(not(target_os = "macos"))]
    Krea2,
}

/// Map a generation family (chosen from a Generate header dropdown) to the
/// right-panel view that hosts it.
#[cfg(not(target_os = "macos"))]
fn family_view(family: crate::generate::GenFamily) -> RightView {
    match family {
        crate::generate::GenFamily::Sdxl => RightView::Sdxl,
        crate::generate::GenFamily::Anima => RightView::Anima,
        crate::generate::GenFamily::Krea2 => RightView::Krea2,
        crate::generate::GenFamily::Flux => RightView::Generate,
        crate::generate::GenFamily::ZImage => RightView::ZImage,
        crate::generate::GenFamily::Ltx => RightView::Ltx,
        crate::generate::GenFamily::Wan => RightView::Wan,
        crate::generate::GenFamily::MiniMax => RightView::MiniMax,
    }
}

impl RightPanelState {
    /// What the panel shows, in a few words — for the work assistant's note
    /// of where the user is (src/assistant.rs).
    pub fn view_label(&self) -> String {
        match self.view {
            RightView::Details => "Image details".to_string(),
            RightView::TagManager => "the Tag Manager".to_string(),
            RightView::Downloader => "the Downloader".to_string(),
            RightView::Civitai => "Civitai resources".to_string(),
            #[cfg(not(target_os = "macos"))]
            RightView::Pixal3D => "Pixal3D".to_string(),
            #[cfg(not(target_os = "macos"))]
            view => match self.generation(view) {
                Some(state) if matches!(view, RightView::Ltx | RightView::Wan | RightView::MiniMax) => {
                    format!("Text to Video — {}", state.family_title())
                }
                Some(state) => format!("Text to Image — {}", state.family_title()),
                None => "Image details".to_string(),
            },
        }
    }

    /// The generation state `view` shows, if it's a generation view.
    #[cfg(not(target_os = "macos"))]
    fn generation(&self, view: RightView) -> Option<&crate::generate::GenerateState> {
        Some(match view {
            RightView::Generate => &self.generate,
            RightView::ZImage => &self.zimage,
            RightView::Ltx => &self.ltx,
            RightView::Wan => &self.wan,
            RightView::MiniMax => &self.minimax,
            RightView::Sdxl => &self.sdxl,
            RightView::Anima => &self.anima,
            RightView::Krea2 => &self.krea2,
            _ => return None,
        })
    }

    /// The Text to Image view that's showing, if one is.
    #[cfg(not(target_os = "macos"))]
    pub fn text_to_image(&mut self) -> Option<&mut crate::generate::GenerateState> {
        Some(match self.view {
            RightView::Sdxl => &mut self.sdxl,
            RightView::Anima => &mut self.anima,
            RightView::Krea2 => &mut self.krea2,
            RightView::Generate => &mut self.generate,
            RightView::ZImage => &mut self.zimage,
            _ => return None,
        })
    }

    /// A generation is running in any of the views.
    #[cfg(not(target_os = "macos"))]
    pub fn generating(&self) -> bool {
        [&self.generate, &self.zimage, &self.ltx, &self.wan, &self.minimax, &self.sdxl, &self.anima, &self.krea2]
            .iter()
            .any(|state| state.busy())
    }

    /// The Text to Image models, in the order their list has them, as the
    /// work assistant chooses among them (`assistant::choose_model`): which
    /// are downloaded, which one's view is showing (`panels`: the right panel
    /// is on screen), and how often the user has generated with each
    /// (`uses`, the settings' hidden count).
    #[cfg(not(target_os = "macos"))]
    pub fn image_models(&self, panels: bool, uses: &std::collections::BTreeMap<String, u32>) -> Vec<crate::assistant::ImageModel> {
        [RightView::Sdxl, RightView::Anima, RightView::Krea2, RightView::Generate, RightView::ZImage]
            .into_iter()
            .filter_map(|view| {
                let mut model = self.generation(view)?.assistant_model();
                model.open = panels && self.view == view;
                model.uses = uses.get(model.key).copied().unwrap_or(0);
                Some(model)
            })
            .collect()
    }

    /// The runs started in each generation view since this was last asked,
    /// by the model's key — main.rs adds them to the settings' count.
    #[cfg(not(target_os = "macos"))]
    pub fn take_runs(&mut self) -> Vec<(&'static str, u32)> {
        [
            &mut self.generate,
            &mut self.zimage,
            &mut self.ltx,
            &mut self.wan,
            &mut self.minimax,
            &mut self.sdxl,
            &mut self.anima,
            &mut self.krea2,
        ]
        .into_iter()
        .map(|state| state.take_runs())
        .filter(|(_, runs)| *runs > 0)
        .collect()
    }

    /// Text to Image, for the work assistant to generate in: the view of
    /// the model it chose (`key`, as [`Self::image_models`] has it), which
    /// it opens. With none chosen: the image model's view that's showing,
    /// or — from anywhere else — Krea 2's.
    #[cfg(not(target_os = "macos"))]
    pub fn open_text_to_image(&mut self, key: Option<&str>) -> &mut crate::generate::GenerateState {
        let chosen = [RightView::Sdxl, RightView::Anima, RightView::Krea2, RightView::Generate, RightView::ZImage]
            .into_iter()
            .find(|view| key.is_some() && self.generation(*view).map(|state| state.assistant_model().key) == key);
        if let Some(view) = chosen {
            self.view = view;
        }
        if !matches!(self.view, RightView::Sdxl | RightView::Anima | RightView::Krea2 | RightView::Generate | RightView::ZImage) {
            self.view = RightView::Krea2;
        }
        match self.view {
            RightView::Sdxl => &mut self.sdxl,
            RightView::Anima => &mut self.anima,
            RightView::Generate => &mut self.generate,
            RightView::ZImage => &mut self.zimage,
            _ => &mut self.krea2,
        }
    }

    /// Text to Video, opened the way its menu entry opens it.
    #[cfg(not(target_os = "macos"))]
    pub fn open_text_to_video(&mut self) {
        if !matches!(self.view, RightView::Ltx | RightView::Wan | RightView::MiniMax) {
            self.view = self.last_video_view;
        }
    }

    /// Open Text to Video (keeping LTX/Wan/MiniMax if already showing, else LTX)
    /// and return its mutable generation state for the Work Assistant.
    #[cfg(not(target_os = "macos"))]
    pub fn open_text_to_video_mut(&mut self) -> &mut crate::generate::GenerateState {
        self.open_text_to_video();
        match self.view {
            RightView::Wan => &mut self.wan,
            RightView::MiniMax => &mut self.minimax,
            _ => &mut self.ltx,
        }
    }

    /// Open a specific Text to Image or Text to Video model view by key
    /// ("sdxl", "anima", "krea2", "flux", "zimage", "ltx", "wan", "minimax").
    #[cfg(not(target_os = "macos"))]
    pub fn open_gen_model(&mut self, key: &str) -> Option<&'static str> {
        let view = match key {
            "sdxl" => RightView::Sdxl,
            "anima" => RightView::Anima,
            "krea2" => RightView::Krea2,
            "flux" => RightView::Generate,
            "zimage" => RightView::ZImage,
            "ltx" => RightView::Ltx,
            "wan" => RightView::Wan,
            "minimax" => RightView::MiniMax,
            _ => return None,
        };
        self.view = view;
        self.generation(view).map(|s| s.family_title())
    }

    /// Concise live summary of the active right-panel tab for the Work Assistant.
    pub fn assistant_tab_context(&self, tag_manager: &crate::tag_manager::TagManagerState) -> String {
        match self.view {
            RightView::TagManager => crate::tag_manager::assistant_summary(tag_manager),
            RightView::Downloader => self.downloader.assistant_summary(),
            RightView::Civitai => self.civitai.assistant_summary(),
            RightView::Details => {
                if self.showing_meta {
                    "Image details is showing embedded generation metadata.".to_string()
                } else if self.is_editing {
                    "Image details is in Edit Text mode (unsaved manual tag edits open).".to_string()
                } else {
                    String::new()
                }
            }
            #[cfg(not(target_os = "macos"))]
            RightView::Pixal3D => "Pixal3D image-to-3D tab is open.".to_string(),
            #[cfg(not(target_os = "macos"))]
            view => {
                let Some(state) = self.generation(view) else {
                    return String::new();
                };
                let prompt = state.current_prompt();
                if prompt.is_empty() {
                    format!("{} prompt box is empty.", state.family_title())
                } else {
                    let safe = crate::research::neutralize(prompt);
                    // (Whole, as a rule: the assistant may be asked to rewrite it.)
                    let capped: String = safe.chars().take(2400).collect();
                    format!("{} prompt box currently has: \"{capped}\".", state.family_title())
                }
            }
        }
    }
}

/// Read-only file metadata shown in the bottom "Image Details" card. A Rust
/// port of the fields surfaced by terminus2's `ImageDetails` Swing panel.
pub struct ImageMeta {
    name: String,
    file_type: String,
    dimensions: String,
    size: String,
    date: String,
    /// A small palette of dominant colors extracted from the image.
    colors: Vec<egui::Color32>,
    /// True when the selected file is a video. The details card then shows a
    /// "Video Info" view (video icon + duration / codec) instead of "Image Info".
    is_video: bool,
    /// True when the selected file is an animated GIF. The card then shows a
    /// "GIF Info" view (gif icon + frame count / duration).
    is_gif: bool,
    /// Playback length, e.g. "12:34" (videos / animated GIFs; "---" otherwise).
    duration: String,
    /// Video codec, e.g. "H.264 (avc1)" (videos only; "---" otherwise).
    codec: String,
    /// Animation frame count, e.g. "48 frames" (GIFs only; "---" otherwise).
    frames: String,
}

impl Default for ImageMeta {
    fn default() -> Self {
        Self {
            name: "---".into(),
            file_type: "---".into(),
            dimensions: "---".into(),
            size: "---".into(),
            date: "---".into(),
            colors: Vec::new(),
            is_video: false,
            is_gif: false,
            duration: "---".into(),
            codec: "---".into(),
            frames: "---".into(),
        }
    }
}

impl ImageMeta {
    /// The placeholder shown in the details card while a background `load_meta`
    /// (full decode + colour extraction) is still running.
    pub(crate) fn loading() -> Self {
        Self {
            name: "Loading...".into(),
            file_type: "...".into(),
            dimensions: "...".into(),
            size: "...".into(),
            date: "...".into(),
            colors: vec![],
            ..Self::default()
        }
    }
}

/// Artist (username) + character tag names for the current image, looked up from
/// the downloader's shared `tag_roles.json` (keyed by md5). Used to colour those
/// tags in the tag box.
#[derive(Default, Clone)]
pub(crate) struct TagRoles {
    pub(crate) artist: std::collections::HashSet<String>,
    pub(crate) character: std::collections::HashSet<String>,
}

/// Maintains the UI state for the right panel, such as the loaded text buffer
/// and whether the user is currently in edit mode.
pub struct RightPanelState {
    pub current_tags: String,
    /// `current_tags` as last read from / written to disk — an edit is unsaved
    /// while the two differ (auto-saved when the selection moves on).
    loaded_tags: String,
    /// How the sidecar was encoded (ANSI / UTF-16 files are read too, and
    /// UTF-16 is written back as UTF-16).
    tags_encoding: crate::sidecar::Encoding,
    /// The sidecar exists but couldn't be read. Editing is blocked so the
    /// empty box can never be saved over the real tags.
    tags_error: Option<String>,
    /// A message for the app's status toast — an edit that couldn't be saved
    /// when the panel moved on (taken by `main.rs` each frame).
    pub notice: Option<String>,
    /// Artist/character tags for the current image (looked up by md5 from the
    /// shared tag_roles.json), so the tag box can colour artist orange / char green.
    tag_roles: TagRoles,
    /// Cached parse of the shared tag_roles.json (its mtime + md5->roles map),
    /// reloaded only when the file changes — so selection changes don't re-parse it.
    roles_cache: Option<(Option<SystemTime>, std::collections::HashMap<String, TagRoles>)>,
    /// Embedded Stable-Diffusion generation metadata for the selected image,
    /// or `None` when the image carries none. Read by `crate::sd_metadata`.
    pub sd_metadata: Option<String>,
    /// The *raw* (unformatted) embedded metadata for the selected image — handed to
    /// the Civitai panel so its `Hashes:` / `TI hashes:` blocks survive intact
    /// (formatting them away hid embeddings). `None` when the image carries none.
    pub sd_metadata_raw: Option<String>,
    /// When true, the tag box shows the (read-only) SD metadata instead of tags.
    pub showing_meta: bool,
    /// State for the Gelbooru downloader view.
    pub downloader: crate::download::DownloaderState,
    /// State for the Civitai resource-info view.
    pub civitai: crate::civitai::CivitaiState,
    /// State for the Pixal3D requirement-setup view (Linux/Windows only).
    #[cfg(not(target_os = "macos"))]
    pub pixal3d: crate::pixal3d::Pixal3DState,
    /// State for the Flux/ComfyUI generation view (Linux/Windows only).
    #[cfg(not(target_os = "macos"))]
    pub generate: crate::generate::GenerateState,
    /// State for the Z-Image generation view (same backend, different model).
    #[cfg(not(target_os = "macos"))]
    pub zimage: crate::generate::GenerateState,
    /// State for the LTX-Video generation view (same backend, video output).
    #[cfg(not(target_os = "macos"))]
    pub ltx: crate::generate::GenerateState,
    /// State for the Wan 2.2 generation view (same backend, video output).
    #[cfg(not(target_os = "macos"))]
    pub wan: crate::generate::GenerateState,
    /// State for the MiniMax H3 generation view (same backend, video output).
    #[cfg(not(target_os = "macos"))]
    pub minimax: crate::generate::GenerateState,
    /// State for the SDXL Base 1.0 generation view (same backend, image output).
    #[cfg(not(target_os = "macos"))]
    pub sdxl: crate::generate::GenerateState,
    /// State for the Anima Base v1.0 generation view (same backend, image output).
    #[cfg(not(target_os = "macos"))]
    pub anima: crate::generate::GenerateState,
    /// State for the Krea 2 Turbo generation view.
    #[cfg(not(target_os = "macos"))]
    pub krea2: crate::generate::GenerateState,
    pub is_editing: bool,

    /// Which view the panel currently shows (Details vs Tag Manager).
    pub view: RightView,

    // --- Delete Confirmation State ---
    pub show_delete_confirm: bool,
    pub skip_delete_confirm: bool,

    last_path: Option<PathBuf>,
    /// Cached metadata for the selected image, recomputed only on selection change.
    meta: ImageMeta,
    /// When edit mode was last entered, used to play a brief "ready to edit"
    /// flash on the tag box. `None` once the flash has finished / never started.
    edit_flash_start: Option<Instant>,
    /// When Copy was last clicked, plus whether it actually copied text (`true`)
    /// or there was nothing to copy (`false`). Drives the Copy button's flash.
    copy_flash: Option<(Instant, bool)>,
    /// When Save was last clicked, plus whether the write succeeded (`true`) or
    /// failed (`false`). Drives the Edit/Save button's green/red flash.
    save_flash: Option<(Instant, bool)>,
    /// Receiver to listen for background metadata loading
    meta_rx: Option<mpsc::Receiver<ImageMeta>>,
    /// Bumped on every new metadata load. A background load reads this and
    /// aborts *before* its heavy full-resolution decode if the selection has
    /// already moved on, so fast navigation can't pile up redundant decodes
    /// that starve the centre viewer and make it flicker.
    meta_gen: Arc<AtomicU64>,
    /// The Text to Image model view last shown (SDXL until one is): the menu's
    /// Text to Image entry comes back to it, not to SDXL every time.
    #[cfg(not(target_os = "macos"))]
    last_image_view: RightView,
    /// The same for Text to Video (LTX until one is shown).
    #[cfg(not(target_os = "macos"))]
    last_video_view: RightView,
}

impl Default for RightPanelState {
    fn default() -> Self {
        Self {
            current_tags: String::new(),
            loaded_tags: String::new(),
            tags_encoding: crate::sidecar::Encoding::Utf8,
            tags_error: None,
            notice: None,
            tag_roles: TagRoles::default(),
            roles_cache: None,
            sd_metadata: None,
            sd_metadata_raw: None,
            showing_meta: false,
            downloader: crate::download::DownloaderState::default(),
            civitai: crate::civitai::CivitaiState::default(),
            #[cfg(not(target_os = "macos"))]
            pixal3d: crate::pixal3d::Pixal3DState::default(),
            #[cfg(not(target_os = "macos"))]
            generate: crate::generate::GenerateState::default(),
            #[cfg(not(target_os = "macos"))]
            zimage: crate::generate::GenerateState::new(crate::generate::GenFamily::ZImage),
            #[cfg(not(target_os = "macos"))]
            ltx: crate::generate::GenerateState::new(crate::generate::GenFamily::Ltx),
            #[cfg(not(target_os = "macos"))]
            wan: crate::generate::GenerateState::new(crate::generate::GenFamily::Wan),
            #[cfg(not(target_os = "macos"))]
            minimax: crate::generate::GenerateState::new(crate::generate::GenFamily::MiniMax),
            #[cfg(not(target_os = "macos"))]
            sdxl: crate::generate::GenerateState::new(crate::generate::GenFamily::Sdxl),
            #[cfg(not(target_os = "macos"))]
            anima: crate::generate::GenerateState::new(crate::generate::GenFamily::Anima),
            #[cfg(not(target_os = "macos"))]
            krea2: crate::generate::GenerateState::new(crate::generate::GenFamily::Krea2),
            is_editing: false,
            view: RightView::default(),
            #[cfg(not(target_os = "macos"))]
            last_image_view: RightView::Sdxl,
            #[cfg(not(target_os = "macos"))]
            last_video_view: RightView::Ltx,
            show_delete_confirm: false,
            skip_delete_confirm: false,
            last_path: None,
            meta: ImageMeta::default(),
            edit_flash_start: None,
            copy_flash: None,
            save_flash: None,
            meta_rx: None,
            meta_gen: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl RightPanelState {
    /// `image`'s tags are open in the Details editor with changes not saved
    /// yet — the AI chat leaves that .txt alone rather than write under them.
    pub fn unsaved_edit(&self, image: &Path) -> bool {
        self.is_editing && self.last_path.as_deref() == Some(image) && self.current_tags != self.loaded_tags
    }

    /// Tags were written to `image`'s .txt from outside the panel (the AI
    /// chat's Tag images mode, the gallery popup): show them, as saved.
    pub fn tags_written(&mut self, image: &Path, text: &str) {
        if self.last_path.as_deref() == Some(image) {
            self.current_tags = text.to_string();
            self.loaded_tags = text.to_string();
            self.tags_error = None;
        }
    }

    /// `image` is about to be moved: an unsaved edit of its tags is written
    /// first, so it travels with the .txt — saved afterwards (on the next
    /// frame's selection change) it went to the old path and left a stray
    /// .txt behind. False when that save failed (don't move then).
    pub fn save_before_move(&mut self, image: &Path) -> bool {
        if !self.unsaved_edit(image) {
            return true;
        }
        let ok = save_tags(self, image);
        if ok {
            self.is_editing = false;
        }
        ok
    }

    /// `image` was deleted: drop an unsaved edit of its tags rather than
    /// write it back afterwards (which recreated the deleted image's .txt).
    pub fn discard_edit_of(&mut self, image: &Path) {
        if self.last_path.as_deref() == Some(image) {
            self.current_tags.clone_from(&self.loaded_tags);
            self.is_editing = false;
        }
    }

    /// Write an unsaved Details edit to disk (the app is closing).
    pub fn save_pending_edit(&mut self) {
        save_on_leave(self);
    }
}

/// The panel is leaving an image with an unsaved edit (another image, another
/// view, the app closing): save it, or say why it wasn't — the image is gone
/// (moved or deleted elsewhere: writing would only leave a .txt with no
/// image) or the write failed. Zip entries are view-only and never written.
fn save_on_leave(state: &mut RightPanelState) {
    if state.is_editing
        && state.current_tags != state.loaded_tags
        && let Some(prev) = state.last_path.clone()
        && !crate::archive::is_entry(&prev)
    {
        if !prev.exists() {
            let name = prev.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            eprintln!("[tags] {} is gone — its tag edit wasn't saved", prev.display());
            state.notice = Some(format!("The tag edit of {name} wasn't saved — the image is gone"));
            // Nor left in the buffer, where the Tag Manager or AI tagging
            // would take it for the image's tags.
            state.current_tags.clone_from(&state.loaded_tags);
        } else if !save_tags(state, &prev) {
            edit_not_saved(state, &prev);
        }
    }
}

/// The AI chat's Tag images view: the right panel held on the Tag Manager,
/// with the same width, card and selection handling as the normal one.
pub fn show_tag_panel(
    ui: &mut egui::Ui,
    state: &mut RightPanelState,
    current_image: Option<&Path>,
    tag_manager: &mut TagManagerState,
    all_images: &[PathBuf],
) {
    // An unsaved edit from the Details view is saved first, so the AI and the
    // Tag Manager never work from text that isn't on disk.
    if state.is_editing {
        save_on_leave(state);
        state.is_editing = false;
    }
    sync_selection(state, current_image, ui.ctx());
    egui::Panel::right("right_details")
        .resizable(false)
        .exact_size(PANEL_WIDTH)
        .show_separator_line(false)
        .frame(egui::Frame::new().fill(BG()).inner_margin(egui::Margin { left: 10, right: 10, top: 0, bottom: 10 }))
        .show_inside(ui, |ui| {
            card_frame(22)
                .inner_margin(egui::Margin { left: 12, right: 12, top: 12, bottom: 12 })
                .show(ui, |ui| {
                    ui.set_min_height(ui.available_height());
                    crate::tag_manager::show(ui, tag_manager, current_image, &mut state.current_tags, all_images);
                });
        });
}

/// Actions that the right panel can request the main app to perform
/// (since the panel itself doesn't own the image list).
pub enum RightPanelAction {
    None,
    /// Request to delete the currently selected image and its sidecar.
    DeleteCurrent,
    /// Request to move the currently selected image and its sidecar.
    MoveCurrent,
}

/// An edit of `image` couldn't be saved as the panel moved on: say so (it
/// used to vanish with only a console line).
fn edit_not_saved(state: &mut RightPanelState, image: &Path) {
    let name = image.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    eprintln!("[tags] couldn't save the edit to {}", sidecar_txt(image).display());
    state.notice = Some(format!("Couldn't save the tag edit of {name}"));
}

/// Write the edited tags of `image` to its sidecar, in the encoding it was
/// read with. An empty edit on an image with no sidecar writes nothing (no
/// stray empty `.txt` files). True on success.
fn save_tags(state: &mut RightPanelState, image: &Path) -> bool {
    if state.tags_error.is_some() {
        return false;
    }
    let txt_path = sidecar_txt(image);
    if !txt_path.exists() && state.current_tags.trim().is_empty() {
        state.loaded_tags.clone_from(&state.current_tags);
        return true;
    }
    let ok = crate::sidecar::write(&txt_path, &state.current_tags, state.tags_encoding).is_ok();
    if ok {
        state.loaded_tags.clone_from(&state.current_tags);
    }
    ok
}

/// Re-read `image`'s tags from disk before an edit starts, so the edit begins
/// from the file as it is now — another view (the gallery popup, the Tag
/// Manager) or another program may have changed it since it was loaded, and
/// saving the stale text would undo that. A read failure keeps what's shown.
fn reload_tags(state: &mut RightPanelState, image: &Path) {
    if let Ok(sc) = crate::sidecar::read(&sidecar_txt(image)) {
        state.current_tags = sc.text;
        state.loaded_tags.clone_from(&state.current_tags);
        state.tags_encoding = sc.encoding;
        state.tags_error = None;
    }
}

/// Load the newly selected image's tags (and kick off its metadata) when the
/// selection changes, saving an unsaved edit of the image being left first.
/// Shared by the right panel and the AI chat's Tag images view.
fn sync_selection(state: &mut RightPanelState, current_image: Option<&Path>, ctx: &egui::Context) {
    if state.last_path.as_deref() != current_image {
        // Leaving an image mid-edit (clicking another thumbnail, arrow keys)
        // saves the edit instead of silently dropping it — unless the image
        // itself is gone (moved or deleted elsewhere): saving then would only
        // leave a .txt with no image.
        save_on_leave(state);
        state.last_path = current_image.map(|p| p.to_path_buf());
        state.is_editing = false;
        state.show_delete_confirm = false; // Reset delete prompt when navigating away
        state.edit_flash_start = None;
        state.copy_flash = None;
        state.save_flash = None;
        state.meta_rx = None; // Cancel any pending task

        if let Some(path) = current_image {
            let txt_path = sidecar_txt(path);
            // Through `archive` so sidecars inside a mounted zip backup load
            // too; ANSI / UTF-16 sidecars decode instead of reading as empty.
            match crate::sidecar::read(&txt_path) {
                Ok(sc) => {
                    state.current_tags = sc.text;
                    state.tags_encoding = sc.encoding;
                    state.tags_error = None;
                }
                Err(e) => {
                    state.current_tags.clear();
                    state.tags_encoding = crate::sidecar::Encoding::Utf8;
                    state.tags_error = Some(e);
                }
            }
            state.loaded_tags.clone_from(&state.current_tags);
            // Look up this image's artist/character roles (by md5) from the shared
            // tag_roles.json, so the tag box can colour those tags.
            state.tag_roles = lookup_tag_roles(&mut state.roles_cache, path);
            // Read embedded SD generation metadata (PNG text chunks / EXIF
            // UserComment) once — both the formatted display text and the raw
            // string the Civitai panel parses. Cheap relative to the decode below.
            let (disp, raw) = crate::sd_metadata::read_both(path);
            state.sd_metadata = disp;
            state.sd_metadata_raw = raw;
            // Default to the .txt tags, but when the image has no tags yet *and*
            // carries embedded generation metadata, open straight to the metadata
            // view so it isn't hidden behind a manual switch. With both present,
            // tags win and the user switches manually.
            state.showing_meta = state.current_tags.trim().is_empty() && state.sd_metadata.is_some();

            // Set temporary loading state for the card
            state.meta = ImageMeta::loading();

            // Spawn a background thread to calculate metadata and heavy colors
            let (tx, rx) = mpsc::channel();
            state.meta_rx = Some(rx);

            // This load's generation. A newer selection bumps the shared counter,
            // letting this thread bail before the expensive decode.
            let generation = state.meta_gen.fetch_add(1, Ordering::SeqCst) + 1;
            let meta_gen = Arc::clone(&state.meta_gen);

            let path_clone = path.to_path_buf();
            let ctx = ctx.clone();

            thread::spawn(move || {
                // Skip the heavy decode entirely if the selection already moved on.
                if meta_gen.load(Ordering::SeqCst) != generation {
                    return;
                }
                let meta = load_meta(&path_clone);
                // Deliver + repaint only if this is still the current selection.
                if meta_gen.load(Ordering::SeqCst) == generation && tx.send(meta).is_ok() {
                    ctx.request_repaint();
                }
            });

        } else {
            state.current_tags.clear();
            state.loaded_tags.clear();
            state.tags_error = None;
            state.tag_roles = TagRoles::default();
            state.sd_metadata = None;
            state.sd_metadata_raw = None;
            state.showing_meta = false;
            state.meta = ImageMeta::default();
        }
    }

}

/// Render the right details panel.
pub fn show(
    ui: &mut egui::Ui,
    state: &mut RightPanelState,
    current_image: Option<&Path>,
    confirm_before_delete: &mut bool,
    tag_manager: &mut TagManagerState,
    all_images: &[PathBuf],
) -> RightPanelAction {
    // 0. Non-blocking check to see if our background thread finished calculating
    if let Some(rx) = &state.meta_rx
        && let Ok(meta) = rx.try_recv() {
            state.meta = meta;
            state.meta_rx = None; // Finished!
        }

    // Remember which generator is showing, for its menu entry to come back to.
    #[cfg(not(target_os = "macos"))]
    match state.view {
        RightView::Sdxl | RightView::Anima | RightView::Krea2 | RightView::Generate | RightView::ZImage => {
            state.last_image_view = state.view;
        }
        RightView::Ltx | RightView::Wan | RightView::MiniMax => state.last_video_view = state.view,
        _ => {}
    }

    // 1. Sync the text box state when the selected image changes.
    sync_selection(state, current_image, ui.ctx());
    // An edit is saved when the menu switches away from Details (as the Tag
    // images view does): the Tag Manager, AI tagging and Add All then work
    // from the file, and the edit isn't left behind in the buffer for them
    // to overwrite.
    if state.view != RightView::Details && state.is_editing {
        save_on_leave(state);
        state.is_editing = false;
    }

    let mut action = RightPanelAction::None;

    // 2. Render the actual panel.
    egui::Panel::right("right_details")
        .resizable(false)
        .exact_size(PANEL_WIDTH)
        .show_separator_line(false)
        // Trim the top margin so the card rises up close to the top bar
        // (left/right/bottom keep the standard 10px breathing room).
        .frame(egui::Frame::new().fill(BG()).inner_margin(egui::Margin { left: 10, right: 10, top: 0, bottom: 10 }))
        .show_inside(ui, |ui| {
            // Trim the card's bottom padding so the Image Details box can sit
            // close to the bottom edge of the panel (other sides keep 12).
            card_frame(22)
                .inner_margin(egui::Margin { left: 12, right: 12, top: 12, bottom: 12 })
                .show(ui, |ui| {
                    // Force the inner UI to claim the entire vertical height of the panel
                    let height = ui.available_height();
                    ui.set_min_height(height);

                    // Menu icon pinned to the card's top-right corner.
                    // Using ui.put allows us to place it exactly on the right edge
                    // without pushing down the centered text below it.
                    let anchor = ui.cursor().min;
                    let width = ui.available_width();
                    let btn_size = 24.0;

                    let gear_rect = egui::Rect::from_min_size(
                        egui::pos2(anchor.x + width - btn_size, anchor.y),
                        egui::vec2(btn_size, btn_size),
                    );

                    let menu_icon = egui::Image::new(egui::include_image!("../icons/menu.svg"))
                        .fit_to_exact_size(egui::vec2(20.0, 20.0))
                        .tint(MUTED());

                    let menu_resp = ui.put(
                        gear_rect,
                        egui::Button::image(menu_icon).frame(false)
                    ).on_hover_text("Menu");

                    // The fully functional Dropdown
                    // In the Settings dropdowns' style: a rounded list, the
                    // current view tinted with a tick.
                    egui::Popup::menu(&menu_resp)
                        .align(egui::RectAlign::BOTTOM_END)
                        .gap(6.0)
                        .frame(crate::settings::dropdown_frame())
                        .show(|ui| {
                            ui.set_width(176.0);
                            ui.spacing_mut().item_spacing.y = 3.0;

                            if crate::settings::dropdown_option(ui, "Details & Actions", None, None, state.view == RightView::Details).clicked()
                            {
                                state.view = RightView::Details;
                                ui.close(); // Fixed deprecation
                            }
                            if crate::settings::dropdown_option(ui, "Civitai Resources", None, None, state.view == RightView::Civitai).clicked()
                            {
                                state.view = RightView::Civitai;
                                ui.close();
                            }
                            if crate::settings::dropdown_option(ui, "Tag Manager", None, None, state.view == RightView::TagManager).clicked()
                            {
                                state.view = RightView::TagManager;
                                ui.close(); // Fixed deprecation
                            }
                            if crate::settings::dropdown_option(ui, "Downloader", None, None, state.view == RightView::Downloader).clicked()
                            {
                                state.view = RightView::Downloader;
                                ui.close();
                            }
                            // Pixal3D — Linux/Windows only (hidden on macOS).
                            #[cfg(not(target_os = "macos"))]
                            if crate::settings::dropdown_option(ui, "Pixal3D", None, None, state.view == RightView::Pixal3D).clicked()
                            {
                                state.view = RightView::Pixal3D;
                                ui.close();
                            }
                            // One "Text to Image" entry for the four image models
                            // (SDXL / Anima / Krea 2 / Flux / Z-Image). It opens the
                            // one last shown (SDXL the first time); the view's header
                            // dropdown switches between them. Stays highlighted while
                            // any of those models is showing.
                            #[cfg(not(target_os = "macos"))]
                            {
                                let t2i_active = matches!(
                                    state.view,
                                    RightView::Sdxl
                                        | RightView::Anima
                                        | RightView::Krea2
                                        | RightView::Generate
                                        | RightView::ZImage
                                );
                                if crate::settings::dropdown_option(ui, "Text to Image", None, None, t2i_active).clicked() {
                                    if !t2i_active {
                                        state.view = state.last_image_view;
                                    }
                                    ui.close();
                                }
                            }
                            // One "Text to Video" entry for the video Directors
                            // (LTX / Wan / MiniMax). It opens the one last shown (LTX
                            // the first time); the view's header dropdown switches
                            // between them.
                            #[cfg(not(target_os = "macos"))]
                            {
                                let t2v_active = matches!(state.view, RightView::Ltx | RightView::Wan | RightView::MiniMax);
                                if crate::settings::dropdown_option(ui, "Text to Video", None, None, t2v_active).clicked() {
                                    if !t2v_active {
                                        state.view = state.last_video_view;
                                    }
                                    ui.close();
                                }
                            }
                        });

                    // --- Swap Views ---
                    // The Tag Manager view completely replaces the Details & Actions UI,
                    // but stays constrained perfectly within the 420px width and 22px rounded box.
                    // Pixal3D is Linux/Windows only; on macOS the variant/field don't
                    // exist, so gate the check behind a platform-safe boolean.
                    #[cfg(not(target_os = "macos"))]
                    let show_pixal3d = state.view == RightView::Pixal3D;
                    #[cfg(target_os = "macos")]
                    let show_pixal3d = false;

                    #[cfg(not(target_os = "macos"))]
                    let show_generate = state.view == RightView::Generate;
                    #[cfg(target_os = "macos")]
                    let show_generate = false;

                    #[cfg(not(target_os = "macos"))]
                    let show_zimage = state.view == RightView::ZImage;
                    #[cfg(target_os = "macos")]
                    let show_zimage = false;

                    #[cfg(not(target_os = "macos"))]
                    let show_ltx = state.view == RightView::Ltx;
                    #[cfg(target_os = "macos")]
                    let show_ltx = false;

                    #[cfg(not(target_os = "macos"))]
                    let show_wan = state.view == RightView::Wan;
                    #[cfg(target_os = "macos")]
                    let show_wan = false;

                    #[cfg(not(target_os = "macos"))]
                    let show_minimax = state.view == RightView::MiniMax;
                    #[cfg(target_os = "macos")]
                    let show_minimax = false;

                    #[cfg(not(target_os = "macos"))]
                    let show_sdxl = state.view == RightView::Sdxl;
                    #[cfg(target_os = "macos")]
                    let show_sdxl = false;

                    #[cfg(not(target_os = "macos"))]
                    let show_anima = state.view == RightView::Anima;
                    #[cfg(target_os = "macos")]
                    let show_anima = false;

                    #[cfg(not(target_os = "macos"))]
                    let show_krea2 = state.view == RightView::Krea2;
                    #[cfg(target_os = "macos")]
                    let show_krea2 = false;

                    if show_pixal3d {
                        #[cfg(not(target_os = "macos"))]
                        crate::pixal3d::show(ui, &mut state.pixal3d, current_image);
                    } else if show_generate {
                        #[cfg(not(target_os = "macos"))]
                        {
                            crate::generate::show(ui, &mut state.generate, None);
                            if let Some(f) = state.generate.family_switch.take() {
                                state.view = family_view(f);
                            }
                        }
                    } else if show_zimage {
                        #[cfg(not(target_os = "macos"))]
                        {
                            crate::generate::show(ui, &mut state.zimage, None);
                            if let Some(f) = state.zimage.family_switch.take() {
                                state.view = family_view(f);
                            }
                        }
                    } else if show_ltx {
                        #[cfg(not(target_os = "macos"))]
                        {
                            crate::generate::show(ui, &mut state.ltx, current_image);
                            if let Some(f) = state.ltx.family_switch.take() {
                                state.view = family_view(f);
                            }
                        }
                    } else if show_wan {
                        #[cfg(not(target_os = "macos"))]
                        {
                            crate::generate::show(ui, &mut state.wan, current_image);
                            if let Some(f) = state.wan.family_switch.take() {
                                state.view = family_view(f);
                            }
                        }
                    } else if show_minimax {
                        #[cfg(not(target_os = "macos"))]
                        {
                            crate::generate::show(ui, &mut state.minimax, current_image);
                            if let Some(f) = state.minimax.family_switch.take() {
                                state.view = family_view(f);
                            }
                        }
                    } else if show_sdxl {
                        #[cfg(not(target_os = "macos"))]
                        {
                            crate::generate::show(ui, &mut state.sdxl, None);
                            if let Some(f) = state.sdxl.family_switch.take() {
                                state.view = family_view(f);
                            }
                        }
                    } else if show_anima {
                        #[cfg(not(target_os = "macos"))]
                        {
                            crate::generate::show(ui, &mut state.anima, None);
                            if let Some(f) = state.anima.family_switch.take() {
                                state.view = family_view(f);
                            }
                        }
                    } else if show_krea2 {
                        #[cfg(not(target_os = "macos"))]
                        {
                            crate::generate::show(ui, &mut state.krea2, None);
                            if let Some(f) = state.krea2.family_switch.take() {
                                state.view = family_view(f);
                            }
                        }
                    } else if state.view == RightView::TagManager {
                        crate::tag_manager::show(ui, tag_manager, current_image, &mut state.current_tags, all_images);
                    } else if state.view == RightView::Downloader {
                        crate::download::show(ui, &mut state.downloader);
                    } else if state.view == RightView::Civitai {
                        crate::civitai::show(ui, &mut state.civitai, current_image, state.sd_metadata_raw.as_deref());
                    } else if let Some(img_path) = current_image {
                        // --- FOOTER SECTION (Strictly Bottom Anchored) ---
                        egui::Panel::bottom("right_footer")
                            .resizable(false)
                            .show_separator_line(false)
                            .frame(egui::Frame::NONE.inner_margin(egui::Margin::ZERO))
                            .show_inside(ui, |ui| {

                                ui.add_space(12.0);

                                // 1. Action Buttons — four equal, fixed-size buttons that
                                //    span the full tag-box width edge to edge. Fixed widths
                                //    mean toggling Edit Text/Save never resizes or shifts them.
                                ui.horizontal(|ui| {
                                    let gap = 8.0;
                                    ui.spacing_mut().item_spacing.x = gap;
                                    let btn_w = (ui.available_width() - gap * 3.0) / 4.0;
                                    let size = egui::vec2(btn_w, 35.0);
                                    let label = |t: &str| egui::RichText::new(t).font(bold(14.0));

                                    // Pills: half the 35-point height (rounded up).
                                    let r = egui::CornerRadius::same(18);
                                    ui.visuals_mut().widgets.inactive.corner_radius = r;
                                    ui.visuals_mut().widgets.hovered.corner_radius = r;
                                    ui.visuals_mut().widgets.active.corner_radius = r;

                                    // Copy flashes green when it copies tags, or amber
                                    // ("warning") when there's nothing to copy — then fades back.
                                    let mut copy_btn = egui::Button::new(label("Copy"));
                                    if let Some(fill) = flash_fill(ui, state.copy_flash, FLASH_GREEN, FLASH_AMBER) {
                                        copy_btn = copy_btn.fill(fill);
                                    }

                                    if ui
                                        .add_sized(size, copy_btn)
                                        .on_hover_text("Copy tags to clipboard")
                                        .clicked()
                                    {
                                        // Copy whichever text is on screen — tags or
                                        // the embedded generation metadata.
                                        let to_copy = if state.showing_meta {
                                            state.sd_metadata.clone().unwrap_or_default()
                                        } else {
                                            state.current_tags.clone()
                                        };
                                        let ok = !to_copy.trim().is_empty();
                                        if ok {
                                            ui.ctx().copy_text(to_copy);
                                        }
                                        state.copy_flash = Some((Instant::now(), ok));
                                    }

                                    // Images inside a mounted zip are view-only: no tag
                                    // edits, moves or deletes (nothing is ever written
                                    // into — or extracted from — the archive).
                                    // An unreadable sidecar is view-only too, so the
                                    // empty box can't be saved over it.
                                    let read_only =
                                        crate::archive::is_entry(img_path) || state.tags_error.is_some();

                                    // Edit/Save slot: flashes green when a save succeeds,
                                    // red when the write fails (stays in edit mode to retry).
                                    let mut edit_btn =
                                        egui::Button::new(label(if state.is_editing { "Save" } else { "Edit Text" }))
                                            .min_size(size);
                                    if let Some(fill) = flash_fill(ui, state.save_flash, FLASH_GREEN, FLASH_RED) {
                                        edit_btn = edit_btn.fill(fill);
                                    }

                                    if ui.add_enabled(!read_only, edit_btn).clicked() {
                                        if !state.is_editing {
                                            reload_tags(state, img_path);
                                        }
                                        if state.showing_meta {
                                            // The metadata view is read-only. Clicking
                                            // Edit Text here drops to the .txt tags view
                                            // in edit mode so tags can be added to a
                                            // metadata-only image. The sidecar is only
                                            // created when something is actually saved.
                                            state.showing_meta = false;
                                            state.is_editing = true;
                                            state.edit_flash_start = Some(Instant::now());
                                            state.save_flash = None;
                                        } else if state.is_editing {
                                            let ok = save_tags(state, img_path);
                                            if ok {
                                                state.is_editing = false; // saved — back to view mode
                                            }
                                            state.save_flash = Some((Instant::now(), ok));
                                        } else {
                                            state.is_editing = true;
                                            state.edit_flash_start = Some(Instant::now());
                                            state.save_flash = None; // clear any stale save flash
                                        }
                                    }

                                    if ui
                                        .add_enabled(!read_only, egui::Button::new(label("Move")).min_size(size))
                                        .clicked()
                                    {
                                        action = RightPanelAction::MoveCurrent;
                                    }

                                    let danger_bg = egui::Color32::from_rgb(180, 40, 40);
                                    let delete_btn =
                                        egui::Button::new(label("Delete").color(egui::Color32::WHITE))
                                            .fill(danger_bg)
                                            .min_size(size);

                                    if ui.add_enabled(!read_only, delete_btn).clicked() {
                                        // Confirm first, unless confirmations are disabled.
                                        if *confirm_before_delete {
                                            state.show_delete_confirm = true;
                                            state.skip_delete_confirm = false; // fresh checkbox
                                        } else {
                                            action = RightPanelAction::DeleteCurrent;
                                        }
                                    }
                                });

                                ui.add_space(10.0);

                                // 2. Image Details Card (Very Bottom) — no trailing
                                //    space so it sits flush near the panel's bottom edge.
                                image_details_section(ui, &state.meta);
                            });

                        // --- MAIN CONTENT SECTION (Stretches to fill middle gap) ---
                        egui::CentralPanel::default()
                            .frame(egui::Frame::NONE.inner_margin(egui::Margin::ZERO))
                            .show_inside(ui, |ui| {

                                // 1. Header
                                ui.vertical_centered(|ui| {
                                    ui.add_space(4.0);
                                    ui.heading(egui::RichText::new("Details & Actions").font(bold(17.0)).color(TEXT()));
                                    ui.add_space(8.0);
                                });

                                // 2. Tags / Metadata Label + switch button. When the
                                //    image carries embedded SD generation metadata, a
                                //    small button (right-aligned) toggles the box
                                //    between the .txt tags and the read-only metadata
                                //    view, mirroring terminus2's switch.
                                ui.horizontal(|ui| {
                                    // Tight gap between the icon and the label.
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    let icon = egui::include_image!("../icons/tag.svg");
                                    ui.add(
                                        egui::Image::new(icon)
                                            .fit_to_exact_size(egui::vec2(18.0, 18.0))
                                            .tint(TEXT()),
                                    );
                                    let title = if state.showing_meta { "Metadata" } else { "Tags" };
                                    ui.label(egui::RichText::new(title).font(bold(14.0)).color(TEXT()));

                                    // Only offer the switch when there are two views to
                                    // flip between — i.e. the image has both .txt tags
                                    // and embedded metadata. With only one (or neither),
                                    // the box already shows the right thing and there's
                                    // nothing to switch to, so the button is hidden.
                                    let has_tags = !state.current_tags.trim().is_empty();
                                    let has_meta = state.sd_metadata.is_some();
                                    if has_tags && has_meta {
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                let to = if state.showing_meta { "Tags" } else { "Metadata" };
                                                let switch_icon =
                                                    egui::include_image!("../icons/window_switch.svg");
                                                let btn = egui::Button::image_and_text(
                                                    egui::Image::new(switch_icon)
                                                        .fit_to_exact_size(egui::vec2(16.0, 16.0))
                                                        .tint(TEXT()),
                                                    egui::RichText::new(to).font(bold(13.0)).color(TEXT()),
                                                )
                                                .frame(false);
                                                if ui
                                                    .add(btn)
                                                    .on_hover_text(
                                                        "Switch between .txt tags and embedded generation metadata",
                                                    )
                                                    .clicked()
                                                {
                                                    // Leave edit mode on switch — saving the
                                                    // edit first (it used to be dropped on the
                                                    // next image change). A failed save stays
                                                    // in edit mode with the red flash.
                                                    let saved = !state.is_editing
                                                        || state.current_tags == state.loaded_tags
                                                        || save_tags(state, img_path);
                                                    if saved {
                                                        state.showing_meta = !state.showing_meta;
                                                        state.is_editing = false;
                                                    } else {
                                                        state.save_flash = Some((Instant::now(), false));
                                                    }
                                                }
                                            },
                                        );
                                    }
                                });
                                ui.add_space(4.0);

                                // 3. Tags / Metadata Text Area. The metadata view is
                                //    always read-only (no editing, no save-back).
                                let showing_meta = state.showing_meta && state.sd_metadata.is_some();
                                let editable = state.is_editing && !showing_meta;
                                if let Some(e) = state.tags_error.as_ref().filter(|_| !showing_meta) {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{e} — editing is off so the file isn't overwritten."
                                        ))
                                        .color(egui::Color32::from_rgb(210, 70, 70))
                                        .font(bold(12.0)),
                                    );
                                    ui.add_space(4.0);
                                }
                                let mut display_text = if showing_meta {
                                    state.sd_metadata.clone().unwrap_or_default()
                                } else {
                                    state.current_tags.clone()
                                };

                                // Artist/character colouring for the tag view (not
                                // the metadata view). Cloned for the layouter closure.
                                let artist_set = state.tag_roles.artist.clone();
                                let character_set = state.tag_roles.character.clone();
                                let highlight_roles = !showing_meta
                                    && (!artist_set.is_empty() || !character_set.is_empty());
                                let role_color = if editable { TEXT() } else { TEXT().gamma_multiply(0.8) };

                                // The box is a FIXED-size rounded frame that always
                                // fills the remaining panel height — it never resizes
                                // and never moves. Long text (e.g. SD metadata) scrolls
                                // *inside* it via the ScrollArea, while the box and its
                                // rounded corners stay put. The TextEdit is frameless
                                // (`.frame(false)`) so it paints no background of its
                                // own that could scroll with the text — the Frame below
                                // is the only box.
                                let radius = egui::CornerRadius::same(22);

                                // Box background, with the "ready to edit" flash pulsing
                                // it toward the accent just after entering edit mode.
                                let box_fill = edit_flash_fill(ui, state.edit_flash_start);

                                // Lock the box height to the remaining space *before*
                                // building the frame, so its size is independent of the
                                // text it holds. A couple of px are shaved off so the 1px
                                // edge stroke and the bottom corner curves finish inside
                                // the panel instead of being clipped flat at its boundary.
                                let box_outer_h = (ui.available_height() - 2.0).max(0.0);
                                let inner_h = (box_outer_h - 24.0).max(0.0); // minus the 12px margins

                                egui::Frame::new()
                                    .fill(box_fill)
                                    .corner_radius(radius)
                                    // Faint edge so the PANEL-on-PANEL box still
                                    // reads (same as the Tag Manager's boxes).
                                    .stroke(egui::Stroke::new(1.0_f32, EDGE()))
                                    .inner_margin(egui::Margin::same(12))
                                    .show(ui, |ui| {
                                        ui.set_height(inner_h); // fixed — never grows with text
                                        ui.set_width(ui.available_width());

                                        // Push the scrollbar into the box's right
                                        // margin so it rides the edge instead of
                                        // sitting on the text (same treatment as
                                        // the left browser / gallery).
                                        const SCROLL_GUTTER: f32 = 12.0;
                                        let mut scroll_ui = crate::edge_scroll_ui(ui, SCROLL_GUTTER);
                                        egui::ScrollArea::vertical()
                                            .auto_shrink([false, false])
                                            .max_height(inner_h)
                                            .show(&mut scroll_ui, |ui| {
                                                ui.set_max_width(ui.available_width() - SCROLL_GUTTER);
                                                // Keep scrolling while a text selection
                                                // is dragged past the box edge.
                                                crate::drag_select_autoscroll(ui);
                                                // Colour artist (orange) / character
                                                // (green) tags via a custom layouter.
                                                let mut layouter = |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap: f32| {
                                                    highlight_tags(ui, buf.as_str(), &artist_set, &character_set, role_color, wrap)
                                                };

                                                if editable {
                                                    // Fill the whole box so clicking anywhere
                                                    // inside it (not just on the first lines)
                                                    // focuses the editor and places the caret.
                                                    // NB: `TextEdit::min_size` only honours
                                                    // width in egui 0.34 — the minimum height
                                                    // comes from `desired_rows`, so convert
                                                    // the box height into a row count.
                                                    let row_h = ui.fonts_mut(|f| f.row_height(&box_font()));
                                                    let fill_rows = (inner_h / row_h).floor().max(4.0) as usize;
                                                    let mut text_edit = crate::emoji::TextEdit::multiline(&mut display_text)
                                                        .desired_width(f32::INFINITY)
                                                        .font(box_font())
                                                        .frame(egui::Frame::NONE) // the Frame above is the box
                                                        .desired_rows(fill_rows);
                                                    if highlight_roles {
                                                        text_edit = text_edit.layouter(&mut layouter);
                                                    }
                                                    ui.add(text_edit);
                                                } else {
                                                    // Display mode: an immutable `&str`
                                                    // buffer ignores every edit, so the
                                                    // text can be highlighted and copied
                                                    // but never changed.
                                                    let meta_color = TEXT().gamma_multiply(0.8);
                                                    // In the metadata view, colour the app
                                                    // stamp ("Clarity TagFlow" green, the
                                                    // version blue) so images made with
                                                    // this app stand out.
                                                    let stamp_meta = showing_meta
                                                        && display_text.contains("Clarity TagFlow");
                                                    let mut stamp_layouter = |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap: f32| {
                                                        highlight_app_stamp(ui, buf.as_str(), meta_color, wrap)
                                                    };
                                                    let mut read_only = display_text.as_str();
                                                    let mut text_edit = crate::emoji::TextEdit::multiline(&mut read_only)
                                                        .desired_width(f32::INFINITY)
                                                        .font(box_font())
                                                        .frame(egui::Frame::NONE) // the Frame above is the box
                                                        .text_color(meta_color);
                                                    if highlight_roles {
                                                        text_edit = text_edit.layouter(&mut layouter);
                                                    } else if stamp_meta {
                                                        text_edit = text_edit.layouter(&mut stamp_layouter);
                                                    }
                                                    ui.add(text_edit);
                                                }
                                            });
                                    });

                                if editable {
                                    state.current_tags = display_text;
                                }
                            });

                    } else {
                        // --- Empty State ---
                        ui.vertical_centered(|ui| {
                            ui.add_space(4.0);
                            ui.heading(egui::RichText::new("Details & Actions").font(bold(17.0)).color(TEXT()));
                            ui.add_space(20.0);
                            ui.label(egui::RichText::new("No image selected").font(bold(13.0)).color(MUTED()));
                        });
                    }
                });
        });

    // --- 3. Delete Confirmation UI (Smaller, Centered Modal) ---
    if state.show_delete_confirm {
        match delete_confirm_dialog(ui.ctx(), "right_panel_confirm_delete", &mut state.skip_delete_confirm) {
            Some(true) => {
                action = RightPanelAction::DeleteCurrent;
                state.show_delete_confirm = false;
                // "Don't ask again" disables (and persists, via Settings) future prompts.
                if state.skip_delete_confirm {
                    *confirm_before_delete = false;
                }
            }
            Some(false) => state.show_delete_confirm = false,
            None => {}
        }
    }

    action
}

// ---------------------------------------------------------------------------
// Image Details card
// ---------------------------------------------------------------------------

const DETAIL_LABEL_W: f32 = 110.0;
const DETAIL_ROW_VPAD: f32 = 3.0;

/// The face of the Tags / Metadata box: the Tag Manager's bold, like all the
/// text of Details & Actions.
pub(crate) fn box_font() -> egui::FontId {
    bold(13.0)
}

pub(crate) fn image_details_section(ui: &mut egui::Ui, meta: &ImageMeta) {
    // Swap the heading + icon to match the selection: "Video Info" (video icon)
    // for videos, "GIF Info" (gif icon) for animated GIFs, else "Image Info".
    ui.horizontal(|ui| {
        // Tight gap between the icon and the heading text.
        ui.spacing_mut().item_spacing.x = 4.0;
        let icon = if meta.is_video {
            egui::include_image!("../icons/video_info.svg")
        } else if meta.is_gif {
            egui::include_image!("../icons/gif_info.svg")
        } else {
            egui::include_image!("../icons/image.svg")
        };
        ui.add(
            egui::Image::new(icon)
                .fit_to_exact_size(egui::vec2(18.0, 18.0))
                .tint(TEXT()),
        );
        let heading = if meta.is_video {
            "Video Info"
        } else if meta.is_gif {
            "GIF Info"
        } else {
            "Image Info"
        };
        ui.label(egui::RichText::new(heading).font(bold(14.0)).color(TEXT()));
    });
    ui.add_space(8.0);

    let frame = egui::Frame::new()
        .fill(PANEL())
        .corner_radius(egui::CornerRadius::same(22)) // match the tag box
        .inner_margin(egui::Margin::symmetric(16, 12))
        // Faint edge so the PANEL-on-PANEL box still reads (same as the tag box
        // and the Tag Manager's boxes).
        .stroke(egui::Stroke::new(1.0_f32, EDGE()));

    frame.show(ui, |ui| {
        ui.set_width(ui.available_width());
        detail_row(ui, "File Name:", &meta.name);
        detail_row(ui, "File Type:", &meta.file_type);
        if meta.is_video {
            // Video-specific facts that are actually useful to see at a glance.
            detail_row(ui, "Resolution:", &meta.dimensions);
            detail_row(ui, "Duration:", &meta.duration);
            detail_row(ui, "Codec:", &meta.codec);
            detail_row(ui, "File Size:", &meta.size);
            detail_row(ui, "Date Modified:", &meta.date);
        } else if meta.is_gif {
            // GIF-specific facts: how many frames and how long it plays. The
            // colour palette is still useful, so keep it too.
            detail_row(ui, "Dimensions:", &meta.dimensions);
            detail_row(ui, "Frames:", &meta.frames);
            detail_row(ui, "Duration:", &meta.duration);
            detail_row(ui, "File Size:", &meta.size);
            detail_row(ui, "Date Modified:", &meta.date);
            detail_color_row(ui, "Colors:", &meta.colors);
        } else {
            detail_row(ui, "Dimensions:", &meta.dimensions);
            detail_row(ui, "File Size:", &meta.size);
            detail_row(ui, "Date Modified:", &meta.date);
            detail_color_row(ui, "Colors:", &meta.colors); // NEW COLOR ROW!
        }
    });
}

fn detail_row(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.add_space(DETAIL_ROW_VPAD);
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            egui::vec2(DETAIL_LABEL_W, 18.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.label(egui::RichText::new(label).font(bold(13.0)).color(TEXT()));
            },
        );

        let unknown = value == "---" || value == "Loading...";
        let color = if unknown { MUTED() } else { TEXT() };
        // A truncated `Label` already shows the full text as a tooltip on hover, so
        // don't add a second `on_hover_text` — that produced two stacked tooltips.
        ui.add(egui::Label::new(egui::RichText::new(value).font(bold(13.0)).color(color)).truncate());
    });
    ui.add_space(DETAIL_ROW_VPAD);
}

/// A specialized row that draws small rounded color squares instead of text.
fn detail_color_row(ui: &mut egui::Ui, label: &str, colors: &[egui::Color32]) {
    ui.add_space(DETAIL_ROW_VPAD);
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            egui::vec2(DETAIL_LABEL_W, 18.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.label(egui::RichText::new(label).font(bold(13.0)).color(TEXT()));
            },
        );

        if colors.is_empty() {
            ui.label(egui::RichText::new("---").font(bold(13.0)).color(MUTED()));
        } else {
            // CHANGED HERE: Use horizontal_wrapped so colors wrap to the next line if there are many!
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.spacing_mut().item_spacing.y = 6.0; // Add vertical spacing for wrapped rows
                for &color in colors {
                    let (rect, _resp) = ui.allocate_exact_size(egui::vec2(16.0, 16.0), egui::Sense::hover());
                    let corner_radius = egui::CornerRadius::same(4);
                    ui.painter().rect_filled(rect, corner_radius, color);
                    ui.painter().rect_stroke(
                        rect,
                        corner_radius,
                        egui::Stroke::new(1.0_f32, EDGE()),
                        egui::StrokeKind::Inside,
                    );
                }
            });
        }
    });
    ui.add_space(DETAIL_ROW_VPAD);
}

/// Read the metadata shown in the details card, including extracting dominant colors.
pub(crate) fn load_meta(path: &Path) -> ImageMeta {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("---")
        .to_string();

    let file_type = path
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty())
        .map(|e| e.to_uppercase())
        .unwrap_or_else(|| "(unknown)".to_string());

    let (size, date) = match std::fs::metadata(path) {
        Ok(md) => {
            let size = human_bytes(md.len());
            let date = md
                .modified()
                .ok()
                .map(format_time)
                .unwrap_or_else(|| "---".to_string());
            (size, date)
        }
        Err(_) => ("---".to_string(), "---".to_string()),
    };

    // Videos: skip the image decode / colour extraction entirely (it can't read a
    // video and would waste time). Read lightweight container facts instead and
    // return a "Video Info" meta.
    if crate::is_video(path) {
        let (dimensions, duration, codec) = read_video_meta(path);
        return ImageMeta {
            name,
            file_type,
            dimensions,
            size,
            date,
            colors: Vec::new(),
            is_video: true,
            is_gif: false,
            duration,
            codec,
            frames: "---".into(),
        };
    }

    // AVIF/HEIC/HEIF/raw can't be read by the `image` crate's header reader or
    // `open()` at all; HDR can but must be tone-mapped to look right. Decode either
    // once via our own path (HDR is always available; the heavy formats only with
    // the `avif` feature) and reuse the result for both the dimensions and the
    // colour palette below.
    let predecoded: Option<image::DynamicImage> = {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        if ext == "svg" {
            // Vector — rasterize at the document's declared size so the
            // dimensions shown are the SVG's own, not the viewer's.
            crate::image_cache::decode_svg(path, 0).map(image::DynamicImage::ImageRgba8)
        } else if ext == "hdr" {
            crate::image_cache::decode_hdr(path).map(image::DynamicImage::ImageRgba8)
        } else if matches!(ext.as_str(), "tif" | "tiff") && image::image_dimensions(path).is_err() {
            // A raw/JPEG-compressed TIFF the `image` crate can't read (rendered
            // image JPEG-compressed in IFD0, raw CFA in a sub-IFD). Recover the
            // embedded camera JPEG so the dimensions and colour palette still show.
            // Normal TIFFs pass `image_dimensions` and skip this (they use the fast
            // header/`open` paths below).
            std::fs::read(path)
                .ok()
                .and_then(|b| crate::raw_preview::largest_embedded_jpeg(&b))
                .map(image::DynamicImage::ImageRgba8)
        } else {
            #[cfg(feature = "avif")]
            {
                if crate::is_extended_extension(&ext) {
                    crate::avif::decode_avif(path).map(image::DynamicImage::ImageRgba8)
                } else {
                    None
                }
            }
            #[cfg(not(feature = "avif"))]
            {
                None
            }
        }
    };

    let dimensions = if let Some(img) = &predecoded {
        format!("{} x {}", img.width(), img.height())
    } else {
        // Use orientation-aware dimensions so a portrait photo (EXIF orientation
        // 6/8) reports the size the user sees, matching the rotated display.
        crate::image_cache::oriented_dimensions(path)
            .map(|(w, h)| format!("{} x {}", w, h))
            .unwrap_or_else(|| "---".to_string())
    };

    // --- COLOR EXTRACTION V3 (Vibrancy & Saturation Weighted) ---
    let mut palette = Vec::new();

    let loaded = match predecoded {
        Some(img) => Some(img),
        None => image::open(path).ok(),
    };
    if let Some(img) = loaded {
        // Bumped to 128x128. We use 'Nearest' filter so thin neon light streaks
        // stay sharp and aren't blurred/blended into the dark background!
        let thumb = img.resize_exact(128, 128, image::imageops::FilterType::Nearest).to_rgba8();

        let mut buckets: std::collections::HashMap<[u8; 3], (u32, u32, u32, u32)> = std::collections::HashMap::new();

        // 1. Group pixels into buckets
        for pixel in thumb.pixels() {
            if pixel[3] < 128 { continue; } // Ignore transparent

            let r = pixel[0];
            let g = pixel[1];
            let b = pixel[2];

            // Ignore almost pure black and pure white so they don't eat up palette slots
            if r < 15 && g < 15 && b < 15 { continue; }
            if r > 240 && g > 240 && b > 240 { continue; }

            // Quantize by dividing by 16 for slightly better color fidelity
            let bucket_key = [r / 16, g / 16, b / 16];

            let entry = buckets.entry(bucket_key).or_insert((0, 0, 0, 0));
            entry.0 += 1;
            entry.1 += r as u32;
            entry.2 += g as u32;
            entry.3 += b as u32;
        }

        // 2. Score buckets based on a mix of FREQUENCY and COLORFULNESS
        let mut scored_buckets: Vec<_> = buckets.into_values().map(|(count, sr, sg, sb)| {
            let avg_r = (sr / count) as u8;
            let avg_g = (sg / count) as u8;
            let avg_b = (sb / count) as u8;

            // Calculate Chroma (how colorful/saturated the color is)
            let c_max = avg_r.max(avg_g).max(avg_b);
            let c_min = avg_r.min(avg_g).min(avg_b);
            let chroma = (c_max - c_min) as f32; // 0 to 255

            // VIBRANCY MULTIPLIER: Boost the "count" artificially if the color is highly saturated.
            // An exponentially weighted curve means a neon color gets up to a
            // massive multiplier compared to a dull gray!
            let weight = 1.0 + (chroma * chroma / 1000.0);

            // We also take the square root of the count so massive walls of background
            // color don't completely drown out smaller details
            let score = (count as f32).sqrt() * weight;

            (score, avg_r, avg_g, avg_b)
        }).collect();

        // Sort by our new score (highest score first)
        scored_buckets.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut distinct_colors: Vec<[u8; 3]> = Vec::new();

        // 3. Extract TRUE average color, filtering out similar ones
        for (_score, avg_r, avg_g, avg_b) in scored_buckets {
            let mut is_distinct = true;

            for &c in &distinct_colors {
                let dr = avg_r as i32 - c[0] as i32;
                let dg = avg_g as i32 - c[1] as i32;
                let db = avg_b as i32 - c[2] as i32;

                // Perceptual distance formula (greens and reds matter more to human eyes than blue)
                let dist_sq = (dr * dr * 3) + (dg * dg * 4) + (db * db * 2);

                // Increased threshold to force maximum variety!
                // It will now actively refuse to pick 5 shades of the same dark blue.
                if dist_sq < 4000 {
                    is_distinct = false;
                    break;
                }
            }

            if is_distinct {
                distinct_colors.push([avg_r, avg_g, avg_b]);
                if distinct_colors.len() == 16 {
                    break;
                }
            }
        }

        // 4. Group final palette into a gorgeous rainbow layout (Hue, then Luminance)
        distinct_colors.sort_by_key(|c| {
            let r = c[0] as f32;
            let g = c[1] as f32;
            let b = c[2] as f32;

            // Rough Hue calculation
            let hue = if r >= g && r >= b { (g - b) / (r - g.min(b)).max(1.0) }
            else if g >= r && g >= b { 2.0 + (b - r) / (g - r.min(b)).max(1.0) }
            else { 4.0 + (r - g) / (b - r.min(g)).max(1.0) };

            let wrapped_hue = ((hue * 60.0) as i32).rem_euclid(360);
            let luminance = (r * 0.299 + g * 0.587 + b * 0.114) as i32;

            // Sort by Hue group, then brightness
            (wrapped_hue / 30, luminance)
        });

        palette = distinct_colors.into_iter().map(|c| {
            egui::Color32::from_rgb(c[0], c[1], c[2])
        }).collect();
    }

    // Animated GIFs get their frame count + play time read cheaply from the
    // container (no pixel decode); the dimensions and palette above still apply.
    let (is_gif, gif_frames, gif_duration) = read_gif_meta(path);

    ImageMeta {
        name,
        file_type,
        dimensions,
        size,
        date,
        colors: palette,
        is_video: false,
        is_gif,
        duration: gif_duration,
        codec: "---".into(),
        frames: gif_frames,
    }
}

/// Read animated-GIF facts: `(is_animated_gif, "N frames", "M:SS")`. A
/// single-frame (static) GIF reports `is_gif = false` so it stays in the normal
/// "Image Info" view. Non-GIFs return all-default.
fn read_gif_meta(path: &Path) -> (bool, String, String) {
    let is_gif_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gif"))
        .unwrap_or(false);
    if !is_gif_ext {
        return (false, "---".into(), "---".into());
    }
    match crate::gif_info::probe(path) {
        // Only treat it as a GIF "animation" when it has more than one frame.
        Some(info) if info.frames > 1 => {
            let frames = format!("{} frames", info.frames);
            let duration = info.duration_secs.map(format_duration).unwrap_or_else(|| "---".into());
            (true, frames, duration)
        }
        _ => (false, "---".into(), "---".into()),
    }
}

/// Read useful video facts — resolution, duration, codec — without external
/// tools. Parses the ISO base-media (MP4 / MOV / M4V) box structure, reading only
/// the small `moov` header rather than the whole (often huge) file. Containers we
/// can't parse (MKV / WebM / AVI / …) return "---" for the unknown fields, so the
/// card still shows the file name, type, size and date.
fn read_video_meta(path: &Path) -> (String, String, String) {
    let unknown = || ("---".to_string(), "---".to_string(), "---".to_string());
    match crate::mp4::probe(path) {
        Some(info) => {
            let resolution = match (info.width, info.height) {
                (Some(w), Some(h)) if w > 0 && h > 0 => format!("{w} x {h}"),
                _ => "---".to_string(),
            };
            let duration = info.duration_secs.map(format_duration).unwrap_or_else(|| "---".into());
            let codec = info.codec.unwrap_or_else(|| "---".into());
            (resolution, duration, codec)
        }
        None => unknown(),
    }
}

/// Format a duration in seconds as `H:MM:SS` (or `M:SS` under an hour).
fn format_duration(secs: f64) -> String {
    let total = secs.round().max(0.0) as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

fn human_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        return format!("{} B", bytes);
    }
    let kb = bytes as f64 / 1024.0;
    if kb < 1024.0 {
        return format!("{:.1} KB", kb);
    }
    let mb = kb / 1024.0;
    if mb < 1024.0 {
        return format!("{:.1} MB", mb);
    }
    let gb = mb / 1024.0;
    format!("{:.1} GB", gb)
}

pub(crate) fn sidecar_txt(img_path: &Path) -> PathBuf {
    img_path.with_extension("txt")
}

/// Tag-role highlight colours (Danbooru-style): artist orange, character green.
const ARTIST_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 150, 50);
const CHARACTER_COLOR: egui::Color32 = egui::Color32::from_rgb(80, 200, 120);

/// Look up an image's artist/character roles by its md5 (the downloaded file's
/// stem) from the shared `tag_roles.json`. The parsed map is cached and only
/// re-read when the file's mtime changes, so rapid selection changes don't
/// re-parse it. Returns empty roles for images not in the map.
pub(crate) fn lookup_tag_roles(
    cache: &mut Option<(Option<SystemTime>, std::collections::HashMap<String, TagRoles>)>,
    img_path: &Path,
) -> TagRoles {
    let path = crate::download::tag_roles_path();
    let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
    // (Re)load the map when the cache is empty or the file changed on disk.
    let stale = cache.as_ref().map(|(m, _)| *m != mtime).unwrap_or(true);
    if stale {
        let map = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.as_object().cloned())
            .map(|obj| {
                let set = |entry: &serde_json::Value, key: &str| -> std::collections::HashSet<String> {
                    entry
                        .get(key)
                        .and_then(|x| x.as_array())
                        .map(|arr| arr.iter().filter_map(|e| e.as_str().map(str::to_string)).collect())
                        .unwrap_or_default()
                };
                obj.into_iter()
                    .map(|(md5, entry)| {
                        (md5, TagRoles { artist: set(&entry, "artist"), character: set(&entry, "character") })
                    })
                    .collect()
            })
            .unwrap_or_default();
        *cache = Some((mtime, map));
    }
    let key = img_path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    cache
        .as_ref()
        .and_then(|(_, map)| map.get(key))
        .cloned()
        .unwrap_or_default()
}

/// Build a colour-highlighted layout for the (comma-separated) tag text: artist
/// tags orange, character tags green, everything else `default_color`.
pub(crate) fn highlight_tags(
    ui: &egui::Ui,
    text: &str,
    artist: &std::collections::HashSet<String>,
    character: &std::collections::HashSet<String>,
    default_color: egui::Color32,
    wrap_width: f32,
) -> std::sync::Arc<egui::Galley> {
    let font_id = box_font();
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = wrap_width;
    // Keep the commas with their token so spacing/positions are preserved exactly.
    for piece in text.split_inclusive(',') {
        let name = piece.trim().trim_end_matches(',').trim();
        let color = if artist.contains(name) {
            ARTIST_COLOR
        } else if character.contains(name) {
            CHARACTER_COLOR
        } else {
            default_color
        };
        job.append(
            piece,
            0.0,
            egui::TextFormat { font_id: font_id.clone(), color, ..Default::default() },
        );
    }
    ui.fonts_mut(|f| f.layout_job(job))
}

/// Colour of the "Clarity TagFlow" app name in the metadata view (green) and of
/// the version number after it (blue) — the stamp generated images carry, so
/// it's obvious at a glance an image was made with this app.
const STAMP_NAME_COLOR: egui::Color32 = egui::Color32::from_rgb(46, 160, 67);
const STAMP_VERSION_COLOR: egui::Color32 = egui::Color32::from_rgb(83, 156, 255);

/// Layouter for the metadata view: paints every "Clarity TagFlow" occurrence
/// green and a following "vX.Y.Z" version token blue; everything else keeps
/// `default_color`. Positions/wrapping are unchanged (text is appended verbatim),
/// so selection and copying still line up exactly.
pub(crate) fn highlight_app_stamp(
    ui: &egui::Ui,
    text: &str,
    default_color: egui::Color32,
    wrap_width: f32,
) -> std::sync::Arc<egui::Galley> {
    const APP: &str = "Clarity TagFlow";
    let font_id = box_font();
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = wrap_width;
    let fmt = |color: egui::Color32| egui::TextFormat {
        font_id: font_id.clone(),
        color,
        ..Default::default()
    };

    let mut rest = text;
    while let Some(pos) = rest.find(APP) {
        job.append(&rest[..pos], 0.0, fmt(default_color));
        job.append(APP, 0.0, fmt(STAMP_NAME_COLOR));
        rest = &rest[pos + APP.len()..];
        // A " vX.Y…" version token right after the name turns blue.
        if let Some(stripped) = rest.strip_prefix(' ') {
            let is_version = stripped.starts_with('v')
                && stripped[1..].starts_with(|c: char| c.is_ascii_digit());
            if is_version {
                let end = stripped
                    .find(char::is_whitespace)
                    .unwrap_or(stripped.len());
                job.append(" ", 0.0, fmt(default_color));
                job.append(&stripped[..end], 0.0, fmt(STAMP_VERSION_COLOR));
                rest = &stripped[end..];
            }
        }
    }
    job.append(rest, 0.0, fmt(default_color));
    ui.fonts_mut(|f| f.layout_job(job))
}

fn format_time(t: SystemTime) -> String {
    let dt: chrono::DateTime<chrono::Local> = t.into();
    dt.format("%Y-%m-%d %H:%M:%S").to_string()
}

/// Duration (seconds) of the "ready to edit" flash on the tag box.
const EDIT_FLASH_SECS: f32 = 0.8;

/// Duration (seconds) of the button result-flashes (Copy / Save).
const FLASH_SECS: f32 = 1.0;
/// Button flash colors: green = success, amber = nothing to do, red = failure.
pub(crate) const FLASH_GREEN: egui::Color32 = egui::Color32::from_rgb(46, 160, 67);
pub(crate) const FLASH_AMBER: egui::Color32 = egui::Color32::from_rgb(200, 145, 40);
pub(crate) const FLASH_RED: egui::Color32 = egui::Color32::from_rgb(200, 55, 55);

/// Fill for a button result-flash, fading from `ok`/`fail` back to the normal
/// button colour over `FLASH_SECS`. `None` once the flash has expired (or there
/// is no flash) — leave the button's default fill alone then. Shared by the
/// right panel and the gallery detail popup.
pub(crate) fn flash_fill(
    ui: &egui::Ui,
    flash: Option<(Instant, bool)>,
    ok: egui::Color32,
    fail: egui::Color32,
) -> Option<egui::Color32> {
    let (start, was_ok) = flash?;
    let elapsed = start.elapsed().as_secs_f32();
    if elapsed >= FLASH_SECS {
        return None;
    }
    let intensity = 1.0 - elapsed / FLASH_SECS;
    let target = if was_ok { ok } else { fail };
    let base = ui.visuals().widgets.inactive.weak_bg_fill;
    ui.ctx().request_repaint(); // animate the fade
    Some(lerp_color(base, target, intensity))
}

/// The tag box's fill, with the "ready to edit" flash pulsing it toward the
/// accent just after entering edit mode. Shared by the right panel and the
/// gallery detail popup.
pub(crate) fn edit_flash_fill(ui: &egui::Ui, start: Option<Instant>) -> egui::Color32 {
    let mut fill = PANEL();
    if let Some(start) = start {
        let elapsed = start.elapsed().as_secs_f32();
        if elapsed < EDIT_FLASH_SECS {
            let t = elapsed / EDIT_FLASH_SECS;          // 0..1
            let envelope = 1.0 - t;                     // overall fade-out
            let osc = (t * std::f32::consts::PI * 2.0).sin().abs(); // two pulses
            let intensity = (envelope * osc).clamp(0.0, 1.0);
            fill = lerp_color(PANEL(), ACCENT1(), intensity * 0.55);
            ui.ctx().request_repaint(); // keep the animation smooth
        }
    }
    fill
}

/// The delete-confirmation modal (warning icon, "Don't ask again" toggle,
/// Cancel / Delete) — shared by the right panel and the gallery detail popup.
/// Returns `Some(true)` when Delete is clicked, `Some(false)` on Cancel, and
/// `None` while the dialog stays open.
pub(crate) fn delete_confirm_dialog(
    ctx: &egui::Context,
    id: &str,
    skip_confirm: &mut bool,
) -> Option<bool> {
    let mut result = None;

    egui::Window::new("Confirm Delete")
        .id(egui::Id::new(id))
        .title_bar(false) // No title bar to keep the UI small and clean
        .resizable(false)
        .collapsible(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO) // Anchor directly in the middle of the screen
        .frame(crate::settings::fresh_window_frame()) // the main Settings window's corners
        .show(ctx, |ui| {
            ui.set_max_width(260.0); // Stop it from stretching too wide

            // Wrap inner elements in vertical_centered so text and buttons line up perfectly
            ui.vertical_centered(|ui| {
                let warn = egui::include_image!("../icons/warning.svg");
                ui.add(
                    egui::Image::new(warn)
                        .fit_to_exact_size(egui::vec2(32.0, 32.0))
                        .tint(egui::Color32::from_rgb(220, 160, 50)),
                );
                ui.add_space(8.0);

                ui.label(
                    egui::RichText::new("Are you sure you want to delete this file?")
                        .font(bold(15.0))
                        .color(TEXT())
                );

                ui.add_space(16.0);

                // "Don't ask again" and the app's toggle, centred as one. The
                // words flip it too.
                const TOGGLE: egui::Vec2 = egui::vec2(40.0, 22.0); // `settings::switch`, in every theme
                let row = egui::vec2(ui.available_width(), TOGGLE.y);
                ui.allocate_ui_with_layout(row, egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    const GAP: f32 = 10.0;
                    ui.spacing_mut().item_spacing.x = 0.0;
                    let words = ui.painter().layout_no_wrap("Don't ask again".to_string(), bold(13.0), TEXT());
                    let total = words.size().x + GAP + TOGGLE.x;
                    ui.add_space(((ui.available_width() - total) / 2.0).max(0.0));
                    let words = ui
                        .add(egui::Label::new(words).selectable(false).sense(egui::Sense::click()))
                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                    if words.clicked() {
                        *skip_confirm = !*skip_confirm;
                    }
                    ui.add_space(GAP);
                    crate::settings::switch(ui, skip_confirm);
                });

                ui.add_space(20.0);

                ui.horizontal(|ui| {
                    let btn_w = 80.0;
                    let gap = 12.0;
                    let total_w = btn_w * 2.0 + gap;

                    // Push the buttons perfectly to the middle of the layout
                    ui.add_space((ui.available_width() - total_w) / 2.0);
                    ui.spacing_mut().item_spacing.x = gap;

                    // Pills, like the panel's buttons: half their 30-point height.
                    let r = egui::CornerRadius::same(15);
                    ui.visuals_mut().widgets.inactive.corner_radius = r;
                    ui.visuals_mut().widgets.hovered.corner_radius = r;
                    ui.visuals_mut().widgets.active.corner_radius = r;

                    let cancel = egui::Button::new(egui::RichText::new("Cancel").font(bold(13.0)));
                    if ui.add_sized(egui::vec2(btn_w, 30.0), cancel).clicked() {
                        result = Some(false);
                    }

                    let danger_bg = egui::Color32::from_rgb(180, 40, 40);
                    let del_btn = egui::Button::new(
                        egui::RichText::new("Delete").font(bold(13.0)).color(egui::Color32::WHITE)
                    ).fill(danger_bg);

                    if ui.add_sized(egui::vec2(btn_w, 30.0), del_btn).clicked() {
                        result = Some(true);
                    }
                });
            });
        });

    result
}

/// Linearly interpolate between two colors in sRGB component space.
fn lerp_color(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    egui::Color32::from_rgb(
        mix(a.r(), b.r()),
        mix(a.g(), b.g()),
        mix(a.b(), b.b()),
    )
}

#[cfg(test)]
mod delete_dialog_tests {
    use super::*;
    use crate::slider::rig::Rig;

    #[derive(Default)]
    struct Open {
        fonts: bool,
        skip: bool,
        answer: Option<bool>,
    }

    fn scene(ui: &mut egui::Ui, s: &mut Open) {
        if s.fonts
            && let Some(answer) = delete_confirm_dialog(ui.ctx(), "test_confirm_delete", &mut s.skip)
        {
            s.answer = Some(answer);
        }
    }

    /// "Don't ask again" is a toggle beside its words, centred as one; either
    /// flips it, and neither answers the question.
    #[test]
    fn dont_ask_again_is_a_toggle() {
        let mut rig = Rig::new(Open::default(), scene);
        crate::install_fallback_fonts(&rig.ctx);
        rig.state.fonts = true;
        rig.idle();
        let words = rig.texts("Don't ask again")[0];
        let toggle = egui::pos2(words.right() + 10.0 + 20.0, words.center().y);
        let middle = (words.left() + toggle.x + 20.0) / 2.0;
        assert!((middle - rig.screen.x / 2.0).abs() < 2.0, "{words:?}");
        let knob = rig.shapes.iter().find_map(|c| match &c.shape {
            egui::Shape::Circle(c) if c.radius == 8.0 => Some(c.center),
            _ => None,
        });
        // (The words' box goes 3 points below the line, for the g.)
        assert!((knob.unwrap().y - (words.center().y - 1.5)).abs() <= 1.0, "{knob:?} {words:?}");

        rig.click(toggle);
        assert!(rig.state.skip);
        rig.idle();
        rig.click(words.center());
        assert!(!rig.state.skip);
        rig.idle();
        assert_eq!(rig.state.answer, None);

        rig.click(toggle);
        let delete = rig.texts("Delete")[0].center();
        rig.click(delete);
        assert!(rig.state.skip && rig.state.answer == Some(true));
    }
}
