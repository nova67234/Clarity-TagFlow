//! "Save location" on the Advanced settings page: where the app's files are,
//! moving them somewhere else, and how far that is.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use eframe::egui;

use super::{MOVE, State, check, files, home, lock, place};
use crate::download::{Way, status_stat};
use crate::settings::{accent_button, button, row_sep, row_with, section};
use crate::theme::MUTED;

/// What the page keeps while it's open.
#[derive(Default)]
pub struct Page {
    /// The bytes of the app's files and of the biggest, once counted.
    size: Arc<Mutex<Option<(u64, u64)>>>,
    counting: bool,
    picked: Option<Picked>,
    /// What a test shows in place of this PC's.
    #[cfg(test)]
    pub(super) pretend: Option<Shown>,
}

/// The folder the user picked, and where in it the files would go (or why they
/// can't). That's known once the files are counted.
struct Picked {
    folder: PathBuf,
    answer: Option<Result<Offer, String>>,
}

#[derive(Clone, PartialEq, Debug)]
pub(super) struct Offer {
    pub to: PathBuf,
    /// The bytes to copy: none on the same drive.
    pub copy: Option<u64>,
    pub free: Option<u64>,
}

/// All the page shows.
#[derive(Clone, PartialEq, Debug)]
pub(super) struct Shown {
    pub place: PathBuf,
    pub size: Option<u64>,
    /// They're not where the app puts them by itself.
    pub moved: bool,
    pub now: Now,
}

#[derive(Clone, PartialEq, Debug)]
pub(super) enum Now {
    Nothing,
    /// A folder was picked, and the files are being counted.
    Checking,
    Offered(Offer),
    Refused(String),
    Moving { to: PathBuf, percent: u32, bytes: u64, all: u64, left: Option<Duration> },
    Ready(PathBuf),
    Failed(String),
    Undoing,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Click {
    Change,
    /// Back to the user's profile.
    Back,
    Move,
    /// Not to the folder that was picked.
    Forget,
    Cancel,
    Retry,
    Restart,
}

impl Page {
    /// Count the files, in the background.
    fn count(&mut self, ctx: &egui::Context) {
        self.counting = true;
        *lock(&self.size) = None;
        let (size, ctx, place) = (self.size.clone(), ctx.clone(), place(&home()));
        std::thread::spawn(move || {
            *lock(&size) = Some(files::size(&place));
            ctx.request_repaint();
        });
    }

    fn pick(&mut self, folder: PathBuf, ctx: &egui::Context) {
        self.picked = Some(Picked { folder, answer: None });
        // (More can be there than when the page opened.)
        self.count(ctx);
    }

    fn shown(&mut self, ctx: &egui::Context) -> Shown {
        #[cfg(test)]
        if let Some(shown) = &self.pretend {
            return shown.clone();
        }
        if !self.counting {
            self.count(ctx);
        }
        let (home, size) = (home(), *lock(&self.size));
        let place = place(&home);
        let moving = lock(&MOVE).clone();
        let now = if let Some(ours) = moving {
            self.picked = None;
            let state = lock(&ours.state).clone();
            match state {
                State::Copying => {
                    let p = &ours.progress;
                    let (bytes, all) = (p.bytes.load(Relaxed), p.all_bytes.load(Relaxed));
                    let left = time_left(all.saturating_sub(bytes), p.copied.load(Relaxed), ours.begun.elapsed());
                    Now::Moving { to: ours.to.clone(), percent: (p.part() * 100.0) as u32, bytes, all, left }
                }
                State::Ready => Now::Ready(ours.to.clone()),
                State::Failed(why) => Now::Failed(why),
                State::Undoing => Now::Undoing,
            }
        } else if let Some(picked) = &mut self.picked {
            if picked.answer.is_none()
                && let Some((all, biggest)) = size
            {
                picked.answer = Some(offer(&home, &picked.folder, all, biggest));
            }
            match &picked.answer {
                None => Now::Checking,
                Some(Ok(offer)) => Now::Offered(offer.clone()),
                Some(Err(why)) => Now::Refused(why.clone()),
            }
        } else {
            Now::Nothing
        };
        Shown { moved: place != home, place, size: size.map(|(all, _)| all), now }
    }

    fn act(&mut self, click: Click, ctx: &egui::Context) {
        let home = home();
        match click {
            Click::Change => {
                if let Some(folder) = rfd::FileDialog::new().set_title("Where to save the app's files").pick_folder() {
                    self.pick(folder, ctx);
                }
            }
            Click::Back => {
                if let Some(folder) = home.parent() {
                    self.pick(folder.to_path_buf(), ctx);
                }
            }
            Click::Move => {
                if let Some(Picked { answer, .. }) = &mut self.picked
                    && let Some(Ok(offer)) = answer
                {
                    match super::start(&home, offer.to.clone(), ctx) {
                        Ok(()) => self.picked = None,
                        Err(why) => *answer = Some(Err(why)),
                    }
                }
            }
            Click::Forget => self.picked = None,
            Click::Cancel => super::cancel(&home, ctx),
            Click::Retry => super::retry(&home, ctx),
            Click::Restart => super::restart(ctx),
        }
    }
}

fn offer(home: &Path, folder: &Path, size: u64, biggest: u64) -> Result<Offer, String> {
    let to = check(home, folder, size, biggest)?;
    let near = to.parent().unwrap_or(folder);
    let same = files::same_drive(&place(home), near).unwrap_or(false);
    Ok(Offer {
        copy: (!same).then_some(size),
        free: crate::train::runs::drive_of(near).map(|d| d.free),
        to,
    })
}

/// How long the `rest` of the bytes takes, going by the `copied` ones. The
/// first seconds say little.
fn time_left(rest: u64, copied: u64, spent: Duration) -> Option<Duration> {
    if copied == 0 || spent < Duration::from_secs(10) {
        return None;
    }
    Some(Duration::from_secs_f64(rest as f64 * spent.as_secs_f64() / copied as f64))
}

/// "about 25 min left".
fn in_words(left: Duration) -> String {
    match left.as_secs() {
        0..60 => "less than a minute left".into(),
        s @ 60..5400 => format!("about {} min left", s.div_ceil(60)),
        s => format!("about {} hours left", (s + 1800) / 3600),
    }
}

/// Bytes in GB, or MB or TB where that's shorter, as the system counts them.
pub(super) fn size(bytes: u64) -> String {
    let k = if cfg!(windows) { 1024.0 } else { 1000.0 };
    let mb = bytes as f64 / (k * k);
    if mb < 1000.0 {
        format!("{mb:.0} MB")
    } else if mb < 100_000.0 {
        format!("{:.1} GB", mb / k)
    } else if mb < 1_000_000.0 {
        format!("{:.0} GB", mb / k)
    } else {
        format!("{:.1} TB", mb / k / k)
    }
}

/// What's in the app's folder. (Elsewhere than on Windows the settings are kept
/// in another one, and a Mac has the pictures it had another PC make, not what
/// makes them.)
const WHAT: &str = if cfg!(windows) {
    "The AI models, ComfyUI, Pixal3D, your chats, pictures and settings."
} else if cfg!(target_os = "macos") {
    "The AI models, your chats and pictures."
} else {
    "The AI models, ComfyUI, Pixal3D, your chats and pictures."
};

/// The section on the page. `on`: Advanced settings are.
pub fn show(ui: &mut egui::Ui, page: &mut Page, on: bool) {
    let shown = page.shown(ui.ctx());
    // One under way can always be seen and stopped.
    let click = ui.add_enabled_ui(on || !matches!(shown.now, Now::Nothing), |ui| draw(ui, &shown)).inner;
    if let Some(click) = click {
        page.act(click, ui.ctx());
    }
}

fn draw(ui: &mut egui::Ui, shown: &Shown) -> Option<Click> {
    let mut click = None;
    section(ui, "Where your files are saved", |ui| {
        let size_now = shown.size.map(|s| format!(" · {}", size(s))).unwrap_or_default();
        let sub = format!(
            "{}{size_now}\n{WHAT} Pick a folder on another drive and they all move there.",
            shown.place.display()
        );
        let idle = matches!(shown.now, Now::Nothing | Now::Checking | Now::Offered(_) | Now::Refused(_));
        let room = if !idle { 0.0 } else if shown.moved { 210.0 } else { 110.0 };
        row_with(ui, "Save location", Some(&sub), room, |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            if idle && button(ui, "Change…").clicked() {
                click = Some(Click::Change);
            }
            if idle && shown.moved && button(ui, "Move back").clicked() {
                click = Some(Click::Back);
            }
        });
        if shown.now != Now::Nothing {
            row_sep(ui);
            under(ui, &shown.now, &mut click);
        }
    });
    click
}

/// The row under the location: a move to agree to, or how far one is.
fn under(ui: &mut egui::Ui, now: &Now, click: &mut Option<Click>) {
    let mut two = |ui: &mut egui::Ui, main: (&str, Click), other: (&str, Click)| {
        ui.spacing_mut().item_spacing.x = 8.0;
        if accent_button(ui, main.0).clicked() {
            *click = Some(main.1);
        }
        if button(ui, other.0).clicked() {
            *click = Some(other.1);
        }
    };
    match now {
        Now::Nothing => {}
        Now::Checking => {
            row_with(ui, "Checking that folder…", Some("Counting your files."), 60.0, |ui| {
                ui.add(egui::Spinner::new().size(18.0).color(MUTED()));
            });
        }
        Now::Offered(offer) => {
            let sub = match offer.copy {
                Some(bytes) => {
                    let free = offer.free.map(|f| format!(", {} free there", size(f))).unwrap_or_default();
                    format!(
                        "{} to copy{free}. You can keep using the app while it copies. The old files are only deleted \
                         once the new ones work.",
                        size(bytes)
                    )
                }
                None => "It's on the same drive, so there's nothing to copy: it only takes a restart.".to_string(),
            };
            row_with(ui, &format!("Move everything to {}?", offer.to.display()), Some(&sub), 230.0, |ui| {
                two(ui, ("Move", Click::Move), ("Cancel", Click::Forget));
            });
        }
        Now::Refused(why) => {
            row_with(ui, "Can't move there", Some(why), 80.0, |ui| {
                if button(ui, "OK").clicked() {
                    *click = Some(Click::Forget);
                }
            });
        }
        Now::Moving { to, percent, bytes, all, left } => {
            let mut sub = format!("To {}", to.display());
            if *all > 0 {
                sub += &format!("\n{} of {}", size(*bytes), size(*all));
            }
            if let Some(left) = left {
                sub += &format!(" · {}", in_words(*left));
            }
            sub += "\nYou can keep using the app.";
            row_with(ui, "Moving your files", Some(&sub), 190.0, |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if button(ui, "Cancel").clicked() {
                    *click = Some(Click::Cancel);
                }
                stat(ui, true, "Moving", *percent);
            });
        }
        Now::Ready(to) => {
            let sub = format!(
                "Everything's copied to {}. Restart the app to use it from there. That deletes the old copy too.",
                to.display()
            );
            row_with(ui, "Ready to switch", Some(&sub), 300.0, |ui| {
                two(ui, ("Restart", Click::Restart), ("Cancel", Click::Cancel));
                stat(ui, false, "Done", 100);
            });
        }
        Now::Failed(why) => {
            let sub = format!("{why} Your files are still where they were.");
            row_with(ui, "The move stopped", Some(&sub), 230.0, |ui| {
                two(ui, ("Try again", Click::Retry), ("Cancel", Click::Cancel));
            });
        }
        Now::Undoing => {
            row_with(ui, "Cancelling the move", Some("Deleting what was copied. Your files are still where they were."), 60.0, |ui| {
                ui.add(egui::Spinner::new().size(18.0).color(MUTED()));
            });
        }
    }
}

/// The downloader's arrow, ring and per cent, pointing up.
fn stat(ui: &mut egui::Ui, running: bool, status: &str, percent: u32) {
    let layout = egui::Layout::top_down(egui::Align::Center);
    ui.allocate_ui_with_layout(egui::vec2(72.0, 56.0), layout, |ui| {
        ui.set_width(72.0);
        status_stat(ui, Way::Up, running, status, (percent, 100), 56.0);
    });
}
