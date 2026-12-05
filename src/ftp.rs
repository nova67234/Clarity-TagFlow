//! FTP/FTPS remote-folder browsing (Settings → FTP/FTPS).
//!
//! When FTP mode is enabled, the top bar's folder button becomes a remote
//! browser: navigate the server's directories and "Load images" pulls that
//! directory's media into a local cache folder, which then loads through the
//! normal folder pipeline — so viewing, tagging, favorites, and generation all
//! work unchanged on the cached copies. (Tags written while browsing land next
//! to the cached files; nothing is uploaded back to the server.)
//!
//! Connections use `suppaftp` (sync, run on background threads) with
//! native-tls for FTPS — the same TLS stack as the app's HTTP client. Each
//! operation opens a fresh connection: simpler than a connection pool, and
//! robust against servers that drop idle control channels.
//!
//! The password is stored encrypted at rest via `src/secret.rs` (Windows
//! DPAPI), like the Civitai/Gelbooru keys — never in the plain settings file.

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

use crate::backup::{FLASH, FLASH_GREEN};

use eframe::egui;
use suppaftp::native_tls::TlsConnector;
use suppaftp::{NativeTlsConnector, NativeTlsFtpStream};

use crate::theme::{ACCENT1, EDGE, FIELD, MUTED, PANEL, TEXT};

/// Everything needed to open one connection. Snapshotted from `Settings` (+ the
/// decrypted password) when an operation starts, so background threads never
/// touch UI state.
#[derive(Clone)]
pub struct FtpParams {
    pub host: String,
    pub port: u16,
    pub user: String,
    pub pass: String,
    pub secure: bool,
}

/// One remote directory entry, parsed from the server's LIST output.
struct RemoteEntry {
    name: String,
    is_dir: bool,
    size: usize,
}

/// Progress messages from the background download worker.
enum DlMsg {
    /// (files done, files total, current file name)
    Progress(usize, usize, String),
    /// All files fetched into the returned local cache directory.
    Done(PathBuf),
    Err(String),
}

/// UI + worker state for the FTP browser. Lives on `ViewerApp`.
#[derive(Default)]
pub struct FtpState {
    /// Decrypted password (stored encrypted on disk; loaded on first use).
    pub password: String,
    pass_loaded: bool,

    /// Whether the remote-browser popup is open (the top bar's folder button
    /// opens it while FTP mode is enabled).
    pub browser_open: bool,
    /// Skip the click-outside close on the frame the browser was opened, so
    /// the folder-button click isn't counted as a click outside.
    pub browser_just_opened: bool,
    /// Current remote directory ("/" rooted).
    cwd: String,
    /// Entries of `cwd`, once listed.
    entries: Option<Vec<RemoteEntry>>,
    list_rx: Option<Receiver<Result<Vec<RemoteEntry>, String>>>,
    error: Option<String>,

    /// In-flight directory download.
    dl_rx: Option<Receiver<DlMsg>>,
    dl_progress: (usize, usize),
    dl_current: String,
    /// What to do when the download finishes: `true` loads the fetched folder
    /// into the browser (the Load button); `false` was a plain "Download All"
    /// save — the browser stays open and shows a note instead.
    dl_load_after: bool,
    /// "Saved N file(s) to …" note after a Download All finishes.
    saved_note: Option<String>,
    /// Set when a download finishes — `main.rs` takes it and loads the folder.
    loaded_dir: Option<PathBuf>,

    /// "Test connection" result for the settings tab.
    test_rx: Option<Receiver<Result<usize, String>>>,
    pub test_status: Option<Result<String, String>>,

    /// Footer button click-flash (Create Backup style): green for `FLASH`,
    /// then the action fires.
    load_flash: Option<Instant>,
    dl_flash: Option<Instant>,
}

impl FtpState {
    /// The decrypted password, loading it from the encrypted file on first use.
    pub fn ensure_password(&mut self) -> &mut String {
        if !self.pass_loaded {
            self.pass_loaded = true;
            self.password = load_password();
        }
        &mut self.password
    }

    /// Build connection params from the settings + stored password.
    pub fn params(&mut self, settings: &crate::settings::Settings) -> FtpParams {
        self.ensure_password();
        FtpParams {
            host: settings.ftp_host.trim().to_string(),
            port: settings.ftp_port,
            user: settings.ftp_user.trim().to_string(),
            pass: self.password.clone(),
            secure: settings.ftp_secure,
        }
    }

    /// Take a finished download's local folder (the app then loads it).
    pub fn take_loaded(&mut self) -> Option<PathBuf> {
        self.loaded_dir.take()
    }

    /// Kick off a "test connection" for the settings tab.
    pub fn start_test(&mut self, params: FtpParams) {
        let (tx, rx) = mpsc::channel();
        self.test_rx = Some(rx);
        self.test_status = None;
        std::thread::spawn(move || {
            let result = (|| {
                let mut ftp = connect(&params)?;
                let n = list_dir(&mut ftp, "/")?.len();
                let _ = ftp.quit();
                Ok(n)
            })();
            let _ = tx.send(result);
        });
    }

    /// Poll the test worker (call each frame the settings tab shows).
    pub fn poll_test(&mut self) -> bool {
        let mut done = false;
        if let Some(rx) = &self.test_rx
            && let Ok(r) = rx.try_recv() {
                self.test_status = Some(match r {
                    Ok(n) => Ok(format!("Connected — {n} entries in /")),
                    Err(e) => Err(e),
                });
                self.test_rx = None;
                done = true;
            }
        done
    }

    /// True while the test worker runs.
    pub fn testing(&self) -> bool {
        self.test_rx.is_some()
    }

    fn start_list(&mut self, params: FtpParams, path: String) {
        let (tx, rx) = mpsc::channel();
        self.list_rx = Some(rx);
        self.entries = None;
        self.error = None;
        std::thread::spawn(move || {
            let result = (|| {
                let mut ftp = connect(&params)?;
                let entries = list_dir(&mut ftp, &path)?;
                let _ = ftp.quit();
                Ok(entries)
            })();
            let _ = tx.send(result);
        });
    }

    /// Fetch `files` from remote `path` into `dest`. `load_after` makes the
    /// finished folder load into the browser (the Load button); without it the
    /// download is a plain save (Download All → the Output folder).
    fn start_download(
        &mut self,
        params: FtpParams,
        path: String,
        files: Vec<String>,
        dest: PathBuf,
        load_after: bool,
    ) {
        let (tx, rx) = mpsc::channel();
        self.dl_rx = Some(rx);
        self.dl_progress = (0, files.len());
        self.dl_current.clear();
        self.dl_load_after = load_after;
        self.saved_note = None;
        std::thread::spawn(move || {
            if let Err(e) = std::fs::create_dir_all(&dest) {
                let _ = tx.send(DlMsg::Err(format!("Create destination dir: {e}")));
                return;
            }
            let result = (|| -> Result<(), String> {
                let mut ftp = connect(&params)?;
                ftp.cwd(&path).map_err(|e| format!("cd {path}: {e}"))?;
                let total = files.len();
                for (i, name) in files.iter().enumerate() {
                    let _ = tx.send(DlMsg::Progress(i, total, name.clone()));
                    let local = dest.join(name);
                    // Skip files already cached (size unknown here — presence is
                    // the cheap check; delete the cache folder to force refetch).
                    if local.exists() {
                        continue;
                    }
                    let data = ftp
                        .retr_as_buffer(name)
                        .map_err(|e| friendly(format!("{name}: {e}")))?
                        .into_inner();
                    // Stage to .part then rename, so an aborted transfer never
                    // looks like a cached file.
                    let part = dest.join(format!("{name}.part"));
                    std::fs::write(&part, &data).map_err(|e| format!("{name}: {e}"))?;
                    std::fs::rename(&part, &local).map_err(|e| format!("{name}: {e}"))?;
                }
                let _ = ftp.quit();
                Ok(())
            })();
            let _ = tx.send(match result {
                Ok(()) => DlMsg::Done(dest),
                Err(e) => DlMsg::Err(e),
            });
        });
    }
}

/// Open (and log into) a connection. FTPS upgrades the control channel with
/// native-tls before login, so credentials never travel in the clear.
fn connect(p: &FtpParams) -> Result<NativeTlsFtpStream, String> {
    if p.host.is_empty() {
        return Err("No host configured (Settings → FTP/FTPS)".into());
    }
    let addr = format!("{}:{}", p.host, p.port);
    let ftp = NativeTlsFtpStream::connect(&addr).map_err(|e| format!("Connect {addr}: {e}"))?;
    let mut ftp = if p.secure {
        let tls = TlsConnector::new().map_err(|e| format!("TLS init: {e}"))?;
        ftp.into_secure(NativeTlsConnector::from(tls), &p.host)
            .map_err(|e| format!("FTPS handshake: {e}"))?
    } else {
        ftp
    };
    let user = if p.user.is_empty() { "anonymous" } else { &p.user };
    ftp.login(user, &p.pass).map_err(|e| format!("Login: {e}"))?;
    Ok(ftp)
}

/// Make an FTP error message actionable. The notable case: hardened FTPS
/// servers that require TLS session resumption on data connections — a feature
/// native-tls can't provide — fail with a cryptic 425; explain the workaround.
fn friendly(e: String) -> String {
    if e.contains("resumption") {
        format!(
            "{e} — this server requires TLS session resumption, which isn't \
             supported yet. Use plain FTP, or relax the server's TLS reuse rule."
        )
    } else {
        e
    }
}

/// LIST a directory into parsed entries (dirs first, then files, both sorted).
fn list_dir(ftp: &mut NativeTlsFtpStream, path: &str) -> Result<Vec<RemoteEntry>, String> {
    let lines = ftp.list(Some(path)).map_err(|e| friendly(format!("List {path}: {e}")))?;
    let mut entries: Vec<RemoteEntry> = lines
        .iter()
        .filter_map(|l| suppaftp::list::File::try_from(l.as_str()).ok())
        .filter(|f| is_plain_name(f.name()))
        .map(|f| RemoteEntry {
            name: f.name().to_string(),
            is_dir: f.is_directory(),
            size: f.size(),
        })
        .collect();
    entries.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then(a.name.to_lowercase().cmp(&b.name.to_lowercase())));
    Ok(entries)
}

/// True for a LIST name that is one plain file name (not `.`/`..`, no `/`, no
/// root or drive). suppaftp keeps whatever the server sends, and the name is
/// joined onto a local folder for downloads — so a hostile server could have
/// written `../../…/x.png` (and its `.part`) anywhere the user can write.
fn is_plain_name(name: &str) -> bool {
    std::path::Path::new(name).file_name() == Some(std::ffi::OsStr::new(name))
}

/// The local cache folder mirroring `host:path` — under the per-user cache dir
/// so it's writable and survivable, but disposable.
fn cache_dir(host: &str, path: &str) -> PathBuf {
    let safe: String = path
        .trim_matches('/')
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' })
        .collect();
    let leaf = if safe.is_empty() { "root".to_string() } else { safe };
    let host_dir = dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("Clarity TagFlow")
        .join("ftp")
        .join(host);
    claim_cache_dir(&host_dir, &leaf, path)
}

/// Marker in each FTP cache folder naming the remote directory it mirrors.
const CACHE_SOURCE_FILE: &str = ".ftp_source";

/// The cache folder for remote `path`, whose flattened name is `leaf`. That
/// name isn't unique — "/a/b", "/a_b" and "/a b" all flatten to "a_b" — and
/// sharing one folder mixed their files and tag .txt sidecars. So a folder
/// records its remote path in a marker, and a path whose leaf another path
/// already owns gets `leaf~<hash>` (no flattened name contains `~`). A folder
/// cached before markers existed is claimed by the first path to load it, so
/// tags written there stay where the user left them.
fn claim_cache_dir(host_dir: &std::path::Path, leaf: &str, path: &str) -> PathBuf {
    let dir = host_dir.join(leaf);
    let marker = dir.join(CACHE_SOURCE_FILE);
    match std::fs::read_to_string(&marker) {
        Ok(owner) if owner == path => dir,
        Ok(_) => host_dir.join(format!("{leaf}~{:016x}", fnv1a(path))),
        Err(_) => {
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(&marker, path);
            dir
        }
    }
}

/// 64-bit FNV-1a — stable across builds (std's hasher isn't guaranteed to
/// be), so a remote path keeps its cache folder between app versions.
fn fnv1a(s: &str) -> u64 {
    s.bytes()
        .fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// Path of the encrypted FTP password file in the app config dir.
fn password_path() -> PathBuf {
    dirs::config_dir()
        .map(|p| p.join("Clarity TagFlow").join("ftp_password.dat"))
        .unwrap_or_else(|| PathBuf::from("ftp_password.dat"))
}

fn load_password() -> String {
    std::fs::read_to_string(password_path())
        .ok()
        .map(|s| crate::secret::unprotect(s.trim()))
        .unwrap_or_default()
}

/// Save the FTP password encrypted. An empty password removes the file.
pub fn save_password(pass: &str) {
    let path = password_path();
    if pass.is_empty() {
        let _ = std::fs::remove_file(&path);
        return;
    }
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    // Owner-only on Linux/macOS, where `protect` is just obfuscation.
    let _ = crate::secret::write_private(&path, crate::secret::protect(pass));
}

/// Join a child onto a "/"-rooted remote path.
fn join_remote(cwd: &str, child: &str) -> String {
    if cwd == "/" {
        format!("/{child}")
    } else {
        format!("{}/{child}", cwd.trim_end_matches('/'))
    }
}

/// `path` as it fits in `max_w`: all of it, or its end after a "…" (cut at a
/// folder where one fits).
fn path_tail(ui: &egui::Ui, path: &str, font: &egui::FontId, max_w: f32) -> String {
    let width = |s: &str| {
        ui.fonts_mut(|f| f.layout_no_wrap(s.to_string(), font.clone(), egui::Color32::PLACEHOLDER)).size().x
    };
    if width(path) <= max_w {
        return path.to_string();
    }
    // The longest tail that fits behind the "…": the tails get wider the
    // earlier they start, so search for where the first fitting one starts.
    let starts: Vec<usize> = path.char_indices().map(|(i, _)| i).chain([path.len()]).collect();
    let fits = |at: usize| width(&format!("…{}", &path[starts[at]..])) <= max_w;
    let (mut lo, mut hi) = (0, starts.len() - 1); // `lo` doesn't fit, `hi` (nothing but the "…") is the fallback
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if fits(mid) { hi = mid } else { lo = mid }
    }
    let tail = &path[starts[hi]..];
    // Start at a folder rather than mid-name, when that loses little.
    let tail = match tail.find('/') {
        Some(slash) if slash > 0 && slash <= tail.len() / 3 => &tail[slash..],
        _ => tail,
    };
    format!("…{tail}")
}

/// Parent of a "/"-rooted remote path ("/" stays "/").
fn parent_remote(cwd: &str) -> String {
    let trimmed = cwd.trim_end_matches('/');
    match trimmed.rfind('/') {
        Some(0) | None => "/".to_string(),
        Some(i) => trimmed[..i].to_string(),
    }
}

/// Render the remote-browser popup (when open) and drive the workers. Call once
/// per frame; returns nothing — a finished download lands in [`FtpState::take_loaded`].
pub fn show_browser(ctx: &egui::Context, state: &mut FtpState, settings: &crate::settings::Settings) {
    // Drain the list worker.
    if let Some(rx) = &state.list_rx
        && let Ok(result) = rx.try_recv() {
            state.list_rx = None;
            match result {
                Ok(entries) => state.entries = Some(entries),
                Err(e) => state.error = Some(e),
            }
        }
    // Drain the download worker (into a Vec first so the `&state.dl_rx` borrow
    // ends before the handlers mutate `state`).
    let msgs: Vec<DlMsg> = match &state.dl_rx {
        Some(rx) => std::iter::from_fn(|| rx.try_recv().ok()).collect(),
        None => Vec::new(),
    };
    for msg in msgs {
        match msg {
            DlMsg::Progress(done, total, name) => {
                state.dl_progress = (done, total);
                state.dl_current = name;
            }
            DlMsg::Done(dir) => {
                state.dl_rx = None;
                if state.dl_load_after {
                    state.loaded_dir = Some(dir);
                    state.browser_open = false;
                } else {
                    let (_, total) = state.dl_progress;
                    state.saved_note =
                        Some(format!("Saved {total} file(s) to {}", dir.display()));
                }
            }
            DlMsg::Err(e) => {
                state.dl_rx = None;
                state.error = Some(e);
            }
        }
    }
    if state.list_rx.is_some() || state.dl_rx.is_some() {
        ctx.request_repaint_after(std::time::Duration::from_millis(120));
    }

    if !state.browser_open {
        return;
    }

    // First open: start at "/".
    if state.entries.is_none() && state.list_rx.is_none() && state.error.is_none() {
        if state.cwd.is_empty() {
            state.cwd = "/".into();
        }
        let params = state.params(settings);
        let cwd = state.cwd.clone();
        state.start_list(params, cwd);
    }

    let mut open = state.browser_open;
    let mut navigate: Option<String> = None;
    let mut load_files: Option<Vec<String>> = None;
    let mut save_files: Option<Vec<String>> = None;

    let win = egui::Window::new("")
        .id(egui::Id::new("ftp_browser"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .frame(crate::settings::fresh_window_frame())
        .show(ctx, |ui| {
            ui.set_width(430.0);

            // Title row: globe icon + host, close button on the right.
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.add(
                    egui::Image::new(egui::include_image!("../icons/ftp_browser.svg"))
                        .fit_to_exact_size(egui::vec2(20.0, 20.0))
                        .tint(TEXT()),
                );
                let title = if settings.ftp_host.trim().is_empty() {
                    "FTP Browser".to_string()
                } else {
                    format!("FTP {}", settings.ftp_host.trim())
                };
                // The close button first, so it keeps its place; the title
                // has what's left and is cut short there (a long host name
                // widened the window). It stays at the top of the row, where
                // the row itself put it.
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(egui::Button::image(
                            egui::Image::new(egui::include_image!("../icons/close.svg"))
                                .fit_to_exact_size(egui::vec2(22.0, 22.0))
                                .tint(TEXT()),
                        ).frame(false))
                        .clicked()
                    {
                        open = false;
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Min), |ui| {
                        ui.add(
                            egui::Label::new(egui::RichText::new(title).heading().color(TEXT()).strong().size(17.0))
                                .truncate(),
                        );
                    });
                });
            });
            ui.add_space(10.0);

            // Path row: up button + current remote path.
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let up = crate::svg_button(
                    ui,
                    egui::include_image!("../icons/folderup.svg"),
                    "Up one directory",
                    22.0,
                    crate::theme::icon_tint(MUTED()),
                );
                if up.clicked() && state.cwd != "/" {
                    navigate = Some(parent_remote(&state.cwd));
                }
                // A path wider than the row shows its end (the folder you're
                // in) after a "…", the whole of it on hover: a deep folder
                // widened the window, more with every level.
                let shown = path_tail(ui, &state.cwd, &egui::FontId::proportional(12.5), ui.available_width());
                let cut = shown != state.cwd;
                let path = ui.add(
                    egui::Label::new(egui::RichText::new(shown).color(MUTED()).size(12.5))
                        .truncate()
                        .show_tooltip_when_elided(false),
                );
                if cut {
                    path.on_hover_text(&state.cwd);
                }
            });
            ui.add_space(6.0);

            // Directory listing.
            egui::Frame::new()
                .fill(PANEL())
                .corner_radius(egui::CornerRadius::same(12))
                .stroke(egui::Stroke::new(1.0_f32, EDGE()))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    egui::ScrollArea::vertical().max_height(300.0).auto_shrink([false, true]).show(ui, |ui| {
                        if let Some(err) = &state.error {
                            ui.add_space(8.0);
                            ui.label(egui::RichText::new(err).color(egui::Color32::from_rgb(210, 70, 70)).size(12.0));
                            ui.add_space(4.0);
                            if ui.add(egui::Button::new("Retry").corner_radius(crate::PILL)).clicked() {
                                state.error = None;
                            }
                        } else if state.entries.is_none() {
                            ui.add_space(12.0);
                            ui.horizontal(|ui| {
                                ui.add(egui::Spinner::new().size(16.0).color(MUTED()));
                                ui.label(egui::RichText::new("Listing…").color(MUTED()).size(12.0));
                            });
                            ui.add_space(12.0);
                        } else if let Some(entries) = &state.entries {
                            if entries.is_empty() {
                                ui.add_space(12.0);
                                ui.label(egui::RichText::new("(empty directory)").color(MUTED()).size(12.0));
                                ui.add_space(12.0);
                            }
                            // macOS-list style rows: fixed height, a rounded
                            // full-row hover highlight on clickable (directory)
                            // rows, and inset hairlines between entries.
                            ui.spacing_mut().item_spacing.y = 0.0;
                            let n = entries.len();
                            for (i, e) in entries.iter().enumerate() {
                                let icon = if e.is_dir {
                                    egui::include_image!("../icons/folder.svg")
                                } else if crate::is_media(std::path::Path::new(&e.name)) {
                                    egui::include_image!("../icons/image.svg")
                                } else {
                                    egui::include_image!("../icons/metadata.svg")
                                };
                                let sense = if e.is_dir { egui::Sense::click() } else { egui::Sense::hover() };
                                let (rect, resp) = ui
                                    .allocate_exact_size(egui::vec2(ui.available_width(), 28.0), sense);
                                if ui.is_rect_visible(rect) {
                                    if e.is_dir && resp.hovered() {
                                        ui.painter().rect_filled(rect, egui::CornerRadius::same(8), FIELD());
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                                    }
                                    // Right-to-left: the size claims the right
                                    // edge first, then icon + name fill what's
                                    // left — a long name truncates with an
                                    // ellipsis instead of spilling past the
                                    // popup edge (hover shows the full name).
                                    let mut row_ui = ui.new_child(
                                        egui::UiBuilder::new()
                                            .max_rect(rect.shrink2(egui::vec2(8.0, 0.0)))
                                            .layout(egui::Layout::right_to_left(egui::Align::Center)),
                                    );
                                    row_ui.spacing_mut().item_spacing.x = 8.0;
                                    if !e.is_dir && e.size > 0 {
                                        row_ui.label(
                                            egui::RichText::new(human_size(e.size)).color(MUTED()).size(11.0),
                                        );
                                    }
                                    row_ui.with_layout(
                                        egui::Layout::left_to_right(egui::Align::Center),
                                        |ui| {
                                            ui.add(
                                                egui::Image::new(icon)
                                                    .fit_to_exact_size(egui::vec2(16.0, 16.0))
                                                    .tint(crate::theme::icon_tint(MUTED())),
                                            );
                                            let full_w = ui
                                                .painter()
                                                .layout_no_wrap(
                                                    e.name.clone(),
                                                    egui::FontId::proportional(13.0),
                                                    TEXT(),
                                                )
                                                .size()
                                                .x;
                                            let clipped = full_w > ui.available_width();
                                            let name = ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(&e.name).color(TEXT()).size(13.0),
                                                )
                                                .truncate(),
                                            );
                                            if clipped {
                                                name.on_hover_text(&e.name);
                                            }
                                        },
                                    );
                                    // Hairline between rows, inset past the icon gutter.
                                    if i + 1 < n {
                                        ui.painter().hline(
                                            (rect.left() + 32.0)..=rect.right(),
                                            rect.bottom(),
                                            egui::Stroke::new(1.0_f32, EDGE()),
                                        );
                                    }
                                }
                                if e.is_dir && resp.clicked() {
                                    navigate = Some(join_remote(&state.cwd, &e.name));
                                }
                            }
                        }
                    });
                });
            ui.add_space(10.0);

            // Footer: media count + the Load button (or download progress).
            let media: Vec<String> = state
                .entries
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .filter(|e| !e.is_dir && crate::is_media(std::path::Path::new(&e.name)))
                .map(|e| e.name.clone())
                .collect();

            if state.dl_rx.is_some() {
                let (done, total) = state.dl_progress;
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().size(16.0).color(ACCENT1()));
                    // Truncate: a long file name would stretch the popup.
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!(
                                "Downloading {}/{} — {}",
                                done + 1,
                                total,
                                state.dl_current
                            ))
                            .color(MUTED())
                            .size(12.0),
                        )
                        .truncate(),
                    );
                });
                let frac = if total == 0 { 0.0 } else { done as f32 / total as f32 };
                ui.add(egui::ProgressBar::new(frac).desired_height(6.0));
            } else {
                if let Some(note) = &state.saved_note {
                    ui.label(
                        egui::RichText::new(note)
                            .color(egui::Color32::from_rgb(80, 190, 120))
                            .size(12.0),
                    );
                    ui.add_space(4.0);
                }
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("{} media file(s) here", media.len()))
                            .color(MUTED())
                            .size(12.0),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Both footer buttons share the Create Backup popup's
                        // footer-button size (14pt, corner-10, 32px tall).
                        let btn_size = egui::vec2(110.0, 32.0);
                        // Plain at rest; flash green on click, then fire once the
                        // flash has lingered for `FLASH` — same as Create Backup.
                        let load_flashing = state.load_flash.is_some();
                        let dl_flashing = state.dl_flash.is_some();
                        let btn = footer_button("Load images", load_flashing.then_some(FLASH_GREEN));
                        if ui
                            .add_enabled_ui(!media.is_empty(), |ui| ui.add_sized(btn_size, btn))
                            .inner
                            .clicked()
                            && !load_flashing
                            && !dl_flashing
                        {
                            state.load_flash = Some(Instant::now());
                        }
                        if state.load_flash.is_some_and(|t| t.elapsed() >= FLASH) {
                            state.load_flash = None;
                            load_files = Some(media.clone());
                        }

                        // Download All: save everything in this directory to
                        // the Output folder (set in the folder popup) without
                        // loading it into the browser.
                        let out = settings.output_folder.trim();
                        let tip = if out.is_empty() {
                            "Save all media in this folder to a destination you pick \
                             (set an Output in the folder button's popup to skip asking)"
                                .to_string()
                        } else {
                            format!("Save all media in this folder to {out}")
                        };
                        let dl_btn = footer_button("Download All", dl_flashing.then_some(FLASH_GREEN));
                        if ui
                            .add_enabled_ui(!media.is_empty(), |ui| ui.add_sized(btn_size, dl_btn))
                            .inner
                            .on_hover_text(tip)
                            .clicked()
                            && !dl_flashing
                            && !load_flashing
                        {
                            state.dl_flash = Some(Instant::now());
                        }
                        if state.dl_flash.is_some_and(|t| t.elapsed() >= FLASH) {
                            state.dl_flash = None;
                            save_files = Some(media);
                        }
                        if state.load_flash.is_some() || state.dl_flash.is_some() {
                            ui.ctx().request_repaint();
                        }
                    });
                });
            }
        });

    // Apply the deferred actions (borrowck: outside the closure).
    if let Some(dir) = navigate {
        state.cwd.clone_from(&dir);
        state.saved_note = None;
        let params = state.params(settings);
        state.start_list(params, dir);
    }
    if let Some(files) = load_files {
        let params = state.params(settings);
        let cwd = state.cwd.clone();
        let dest = cache_dir(&params.host, &cwd);
        state.start_download(params, cwd, files, dest, true);
    }
    if let Some(files) = save_files {
        // Download All: into the Output folder, or ask when none is set.
        let out = settings.output_folder.trim();
        let dest = if out.is_empty() {
            rfd::FileDialog::new().pick_folder()
        } else {
            Some(PathBuf::from(out))
        };
        if let Some(dest) = dest {
            let params = state.params(settings);
            let cwd = state.cwd.clone();
            state.start_download(params, cwd, files, dest, false);
        }
    }
    // Click outside dismisses, like the other popups (an in-flight download
    // keeps going — messages are still drained at the top of `show_browser`).
    // Skipped on the opening frame, when the folder-button click would count
    // as a click outside.
    if state.browser_just_opened {
        state.browser_just_opened = false;
    } else if let Some(win) = &win
        && win.response.clicked_elsewhere()
    {
        open = false;
    }
    state.browser_open = open;
    // Re-list on next open so a fresh session starts from a live listing.
    if !state.browser_open && state.dl_rx.is_none() {
        state.entries = None;
        state.error = None;
        state.saved_note = None;
    }
}

/// "12.3 MB"-style size.
fn human_size(bytes: usize) -> String {
    let b = bytes as f64;
    if b >= 1024.0 * 1024.0 * 1024.0 {
        format!("{:.1} GB", b / (1024.0 * 1024.0 * 1024.0))
    } else if b >= 1024.0 * 1024.0 {
        format!("{:.1} MB", b / (1024.0 * 1024.0))
    } else if b >= 1024.0 {
        format!("{:.0} KB", b / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

/// A footer button matching the Create Backup popup (corner-10, 14pt).
/// `fill` Some → filled with white text (click flash); None → plain TEXT label.
fn footer_button(label: &str, fill: Option<egui::Color32>) -> egui::Button<'static> {
    let text = if fill.is_some() { egui::Color32::WHITE } else { TEXT() };
    let mut btn = egui::Button::new(egui::RichText::new(label).color(text).size(14.0)).corner_radius(crate::PILL);
    if let Some(c) = fill {
        btn = btn.fill(c);
    }
    btn
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_path_helpers() {
        assert_eq!(join_remote("/", "pub"), "/pub");
        assert_eq!(join_remote("/pub", "example"), "/pub/example");
        assert_eq!(parent_remote("/pub/example"), "/pub");
        assert_eq!(parent_remote("/pub"), "/");
        assert_eq!(parent_remote("/"), "/");
    }

    #[test]
    fn only_plain_list_names_are_accepted() {
        for ok in ["a.png", "my photo.jpg", "..hidden", "x..png"] {
            assert!(is_plain_name(ok), "{ok}");
        }
        for bad in ["", ".", "..", "../x.png", "../../etc/x.png", "/abs/x.png", "sub/x.png", "x.png/"] {
            assert!(!is_plain_name(bad), "{bad}");
        }
        // The real LIST parser keeps such names verbatim — hence the filter.
        let f = suppaftp::list::File::try_from("-rw-r--r-- 1 u g 10 Jan 01 2020 ../../x.png").unwrap();
        assert!(!is_plain_name(f.name()), "{}", f.name());
    }

    #[test]
    fn colliding_remote_paths_get_separate_cache_folders() {
        let host_dir = std::env::temp_dir().join(format!("ctf_ftp_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&host_dir);

        let ab = claim_cache_dir(&host_dir, "a_b", "/a/b");
        let a_b = claim_cache_dir(&host_dir, "a_b", "/a_b");
        assert_eq!(ab, host_dir.join("a_b"));
        assert_ne!(a_b, ab, "\"/a_b\" must not share \"/a/b\"'s folder");
        // Each path keeps mapping to its own folder.
        assert_eq!(claim_cache_dir(&host_dir, "a_b", "/a/b"), ab);
        assert_eq!(claim_cache_dir(&host_dir, "a_b", "/a_b"), a_b);

        // A folder cached before markers existed is kept by the first claimant.
        std::fs::create_dir_all(host_dir.join("c_d")).unwrap();
        assert_eq!(claim_cache_dir(&host_dir, "c_d", "/c d"), host_dir.join("c_d"));
        assert_ne!(claim_cache_dir(&host_dir, "c_d", "/c/d"), host_dir.join("c_d"));

        let _ = std::fs::remove_dir_all(&host_dir);
    }

    /// Live integration test against Rebex's public read-only FTP test server
    /// (network + external service → `#[ignore]`; run explicitly with
    /// `cargo test ftp -- --ignored`). Exercises connect, login, LIST parsing,
    /// directory navigation, and a real file download.
    #[test]
    #[ignore]
    fn lists_and_downloads_from_public_test_server() {
        let params = FtpParams {
            host: "test.rebex.net".into(),
            port: 21,
            user: "demo".into(),
            pass: "password".into(),
            secure: false,
        };
        let mut ftp = connect(&params).expect("connect + login");
        let root = list_dir(&mut ftp, "/").expect("list /");
        eprintln!("root: {:?}", root.iter().map(|e| (&e.name, e.is_dir)).collect::<Vec<_>>());
        assert!(root.iter().any(|e| e.name == "readme.txt"), "readme.txt expected in /");

        let data = ftp
            .retr_as_buffer("readme.txt")
            .expect("download readme.txt")
            .into_inner();
        assert!(!data.is_empty(), "readme.txt should have content");
        eprintln!("downloaded readme.txt: {} bytes", data.len());
        let _ = ftp.quit();
    }

    /// FTPS (explicit TLS): the control-channel upgrade + login must work. The
    /// Rebex server then demands TLS session resumption on DATA connections —
    /// a hardening native-tls can't satisfy — so a LIST either succeeds (a
    /// laxer server) or fails with our friendly resumption message; anything
    /// else is a real regression.
    #[test]
    #[ignore]
    fn connects_over_ftps() {
        let params = FtpParams {
            host: "test.rebex.net".into(),
            port: 21,
            user: "demo".into(),
            pass: "password".into(),
            secure: true,
        };
        let mut ftp = connect(&params).expect("FTPS connect + login");
        match list_dir(&mut ftp, "/") {
            Ok(root) => {
                eprintln!("ftps root entries: {}", root.len());
                assert!(!root.is_empty());
            }
            Err(e) => {
                eprintln!("ftps list: {e}");
                assert!(e.contains("resumption"), "unexpected FTPS error: {e}");
            }
        }
        let _ = ftp.quit();
    }

    /// A path too wide for its row shows its end — the folder you're in —
    /// after a "…", from a folder's start where that loses little.
    #[test]
    fn a_long_path_shows_its_end() {
        let font = egui::FontId::proportional(12.5);
        let deep = "/home/someone/pictures/2026/holidays/italy/florence/day-3/selected/edited";
        let _ = egui::Context::default().run_ui(Default::default(), |ui| {
            let width = |s: &str| {
                ui.fonts_mut(|f| f.layout_no_wrap(s.to_string(), font.clone(), egui::Color32::WHITE)).size().x
            };
            assert_eq!(path_tail(ui, "/pub/pictures", &font, 300.0), "/pub/pictures");
            assert_eq!(path_tail(ui, deep, &font, width(deep)), deep, "a path that just fits is shown whole");
            for max_w in [40.0, 90.0, 150.0, 240.0, 330.0] {
                let shown = path_tail(ui, deep, &font, max_w);
                let tail = shown.strip_prefix('…').unwrap_or_else(|| panic!("{max_w}: {shown}"));
                assert!(deep.ends_with(tail) && tail.len() < deep.len(), "{max_w}: {shown}");
                assert!(width(&shown) <= max_w, "{max_w}: {shown} is {} wide", width(&shown));
            }
            assert!(path_tail(ui, deep, &font, 240.0).starts_with("…/"), "{}", path_tail(ui, deep, &font, 240.0));
            assert!(path_tail(ui, deep, &font, 240.0).ends_with("/selected/edited"));
            assert_eq!(path_tail(ui, deep, &font, 2.0), "…", "no room at all");
        });
    }
}
