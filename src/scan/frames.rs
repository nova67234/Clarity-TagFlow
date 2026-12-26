//! Find Issues' Video frames tab: turns videos into images, every frame of
//! them. Shown with Settings → Files & Safety → Advanced settings on. The
//! work itself is src/frames.rs; this is its window: what to read (one video,
//! or every one in a folder), what to save as, how it's going, and a row per
//! finished video that opens its images in the app.

use super::*;
use crate::frames::{Extracted, Format, Job, Note, size};
use crate::settings::segmented;

/// Where the videos come from.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Source {
    #[default]
    One,
    /// Every video in the window's folder and the folders in it.
    Folder,
}

/// Where a job is.
#[derive(Clone, Debug, PartialEq)]
enum Step {
    /// Downloading ffmpeg, this many percent.
    Getting(u32),
    /// Reading how long the videos are.
    Looking,
    /// Waiting to be told to go on: about this many images and bytes.
    Asking { images: u64, bytes: u64 },
    /// On video `at` of `of`.
    Video { at: usize, of: usize, name: String, images: u64, part: Option<f32> },
}

/// How the last job ended.
#[derive(Debug, PartialEq)]
enum End {
    Finished,
    Cancelled,
    Failed(String),
}

#[derive(Default)]
pub(super) struct Frames {
    source: Source,
    /// The one video, as shown in its field.
    video: String,
    format: Format,
    job: Option<Job>,
    step: Option<Step>,
    /// The videos done with, in order.
    done: Vec<Extracted>,
    end: Option<End>,
    /// Why Extract Frames didn't start, shown under the field.
    field_error: Option<String>,
    /// There's no ffmpeg here yet: looked for when the window opens.
    no_tool: bool,
    cancelling: bool,
    runs: u32,
    start_flash: Option<Instant>,
    cancel_flash: Option<Instant>,
}

impl Frames {
    /// The window is opening, with `showing` in the viewer: a video there is
    /// the one it offers.
    pub(super) fn opened(&mut self, showing: Option<&Path>) {
        self.no_tool = crate::frames::find_tool().is_none();
        if self.job.is_none()
            && let Some(v) = showing.filter(|p| crate::is_video(p) && !crate::archive::is_entry(p))
        {
            self.source = Source::One;
            self.video = v.display().to_string();
            self.field_error = None;
        } else if self.job.is_none() && self.video.is_empty() && self.done.is_empty() {
            self.source = Source::Folder;
        }
    }

    pub(super) fn drain(&mut self, ctx: &egui::Context) {
        while let Some(job) = &self.job {
            let note = match job.notes.try_recv() {
                Ok(n) => n,
                Err(mpsc::TryRecvError::Empty) => break,
                // Gone without its Done: it crashed.
                Err(mpsc::TryRecvError::Disconnected) => Note::Done(Some("It stopped unexpectedly.".to_string())),
            };
            self.take(note);
        }
        if self.job.is_some() {
            ctx.request_repaint_after(Duration::from_millis(200));
        }
    }

    fn take(&mut self, note: Note) {
        match note {
            Note::Getting(pct) => self.step = Some(Step::Getting(pct)),
            Note::Ask { images, bytes } => self.step = Some(Step::Asking { images, bytes }),
            Note::Video { at, of, path } => {
                self.step = Some(Step::Video { at, of, name: file_name(&path), images: 0, part: None });
            }
            Note::Images { images: n, part: p } => {
                if let Some(Step::Video { images, part, .. }) = &mut self.step {
                    *images = n;
                    *part = p.or(*part);
                }
            }
            Note::Finished(e) => self.done.push(e),
            Note::Done(why) => {
                self.job = None;
                self.step = None;
                self.no_tool = crate::frames::find_tool().is_none();
                self.end = Some(match why {
                    _ if self.cancelling => End::Cancelled,
                    Some(why) => End::Failed(why),
                    None => End::Finished,
                });
                self.cancelling = false;
            }
        }
    }

    fn images(&self) -> u64 {
        self.done.iter().map(|e| e.images).sum()
    }

    /// The videos to read, or what's wrong with what's chosen.
    fn videos(&self, folder: &str) -> Result<Vec<PathBuf>, String> {
        match self.source {
            Source::One => {
                let video = PathBuf::from(self.video.trim());
                if self.video.trim().is_empty() {
                    Err("Choose a video first.".to_string())
                } else if !video.is_file() {
                    Err("Can't find that video. Check the path, or use Choose video\u{2026}".to_string())
                } else if !crate::is_video(&video) {
                    Err("That isn't a video.".to_string())
                } else {
                    Ok(vec![video])
                }
            }
            Source::Folder => {
                let dir = PathBuf::from(folder.trim());
                if folder.trim().is_empty() {
                    return Err("Choose a folder first.".to_string());
                }
                if !dir.is_dir() {
                    return Err("Can't find that folder. Check the path, or use Choose folder\u{2026}".to_string());
                }
                let mut videos: Vec<PathBuf> = gather_files(&dir).into_iter().filter(|p| crate::is_video(p)).collect();
                videos.sort();
                if videos.is_empty() { Err("There are no videos in that folder.".to_string()) } else { Ok(videos) }
            }
        }
    }

    fn start(&mut self, folder: &str, ctx: &egui::Context) {
        if self.job.is_some() {
            return;
        }
        match self.videos(folder) {
            Err(why) => self.field_error = Some(why),
            Ok(videos) => {
                self.field_error = None;
                self.done.clear();
                self.end = None;
                self.cancelling = false;
                self.step = Some(Step::Looking);
                self.runs = self.runs.wrapping_add(1);
                let ctx = ctx.clone();
                self.job = Some(Job::start(videos, self.format, move || ctx.request_repaint()));
            }
        }
    }

    /// Does what a button said once its flash has shown, as the scan's do.
    pub(super) fn fire_flash(&mut self, folder: &str, ctx: &egui::Context) {
        if self.start_flash.is_some_and(|t| t.elapsed() >= FLASH) {
            self.start_flash = None;
            match (&self.job, &self.step) {
                (Some(job), Some(Step::Asking { .. })) => {
                    job.go();
                    self.step = Some(Step::Looking);
                }
                _ => self.start(folder, ctx),
            }
        }
        if self.cancel_flash.is_some_and(|t| t.elapsed() >= FLASH) {
            self.cancel_flash = None;
            if let Some(job) = &self.job {
                job.cancel();
                self.cancelling = true;
            }
        }
        if self.start_flash.is_some() || self.cancel_flash.is_some() {
            ctx.request_repaint();
        }
    }
}

/// The tab: its cards and its footer. The folder to show in the browser, when
/// a finished video's images were asked for.
pub(super) fn show(ui: &mut egui::Ui, tab: &mut Frames, folder: &mut String) -> Option<PathBuf> {
    let mut open = None;
    section_label(ui, "VIDEO");
    ui.add_space(8.0);
    let submitted = source_card(ui, tab, folder);
    if tab.job.is_some() || tab.end.is_some() {
        ui.add_space(14.0);
        card(ui, |ui| progress_card(ui, tab, &mut open));
    }
    ui.add_space(20.0);
    footer(ui, tab, submitted, &mut open);
    open
}

/// What to read and what to save it as. True when Enter was pressed in the
/// field.
fn source_card(ui: &mut egui::Ui, tab: &mut Frames, folder: &mut String) -> bool {
    let enabled = tab.job.is_none();
    let mut submitted = false;
    card(ui, |ui| {
        ui.add_enabled_ui(enabled, |ui| {
            let w = (ui.available_width() - 6.0) / 2.0;
            let choices = [(Source::One, "One video"), (Source::Folder, "Whole folder")];
            if segmented(ui, "frames_source", &mut tab.source, &choices, w) {
                tab.field_error = None;
            }
        });
        ui.add_space(12.0);
        let one = tab.source == Source::One;
        let field = if one {
            path_pill(ui, "frames_video_field", "Choose video\u{2026}", "No video selected", &mut tab.video, enabled)
        } else {
            path_pill(ui, "frames_folder_field", "Choose folder\u{2026}", "No folder selected", folder, enabled)
        };
        submitted = field.submitted;
        if field.changed {
            tab.field_error = None;
        }
        if field.browse && one {
            let mut dialog = rfd::FileDialog::new().add_filter("Videos", crate::VIDEO_EXTENSIONS);
            let from = Path::new(tab.video.trim()).parent().filter(|d| d.is_dir()).map(Path::to_path_buf);
            if let Some(dir) = from.or_else(|| Some(PathBuf::from(folder.trim())).filter(|d| d.is_dir())) {
                dialog = dialog.set_directory(dir);
            }
            if let Some(video) = dialog.pick_file() {
                tab.video = video.display().to_string();
                tab.field_error = None;
            }
        } else if field.browse && pick_folder(folder) {
            tab.field_error = None;
        }
        if let Some(e) = &tab.field_error {
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.add_space(16.0);
                ui.label(RichText::new(e).color(tone(Tone::Bad)).size(12.0));
            });
        }
        ui.add_space(14.0);
        divider(ui, 4.0);
        ui.add_space(14.0);
        ui.add_enabled_ui(enabled, |ui| {
            ui.horizontal(|ui| {
                const SEG_W: f32 = 52.0;
                let text_w = ui.available_width() - 2.0 * SEG_W - 6.0 - 16.0;
                ui.vertical(|ui| {
                    ui.set_width(text_w);
                    ui.spacing_mut().item_spacing.y = 4.0;
                    ui.label(RichText::new("Save as").color(TEXT()).font(bold(13.5)));
                    let about = match tab.format {
                        Format::Jpg => "Close to the video's own quality.",
                        Format::Png => "Every pixel exact, about 5 times the size.",
                    };
                    ui.label(RichText::new(about).color(MUTED()).size(12.0));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    segmented(ui, "frames_format", &mut tab.format, &[(Format::Jpg, "JPG"), (Format::Png, "PNG")], SEG_W);
                });
            });
        });
        if tab.no_tool && tab.job.is_none() {
            ui.add_space(12.0);
            let note = match crate::frames::tool_mb() {
                Some(mb) => format!("Videos are read with ffmpeg. It's downloaded the first time ({mb} MB)."),
                None => "Videos are read with ffmpeg, which has to be installed first.".to_string(),
            };
            ui.label(RichText::new(note).color(MUTED()).size(12.0));
        }
    });
    submitted
}

/// How it's going, or how it went, over a row for each video done.
fn progress_card(ui: &mut egui::Ui, tab: &Frames, open: &mut Option<PathBuf>) {
    match (&tab.step, &tab.end) {
        (Some(step), _) => step_lines(ui, tab, step),
        (None, Some(end)) => {
            let (icon, colour, text) = end_words(tab, end);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                ui.add(egui::Image::new(icon).fit_to_exact_size(egui::vec2(16.0, 16.0)).tint(colour));
                ui.add(egui::Label::new(RichText::new(text).color(TEXT()).size(12.5)).wrap());
            });
        }
        (None, None) => {}
    }
    if tab.done.is_empty() {
        return;
    }
    ui.add_space(14.0);
    egui::Frame::new()
        .fill(well_fill())
        .corner_radius(egui::CornerRadius::same(WELL_R))
        .inner_margin(egui::Margin::symmetric(0, 3))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 0.0;
            // As the scan's list: half of the next row shows there are more.
            let h = (tab.done.len() as f32).min(4.5) * ROW_H;
            let scrolls = tab.done.len() > 4;
            egui::ScrollArea::vertical()
                .id_salt(("frames_done", tab.runs))
                .max_height(h)
                .min_scrolled_height(h)
                .auto_shrink([false, true])
                .stick_to_bottom(true)
                .show_rows(ui, ROW_H, tab.done.len(), |ui, range| {
                    ui.set_width((ui.available_width() - if scrolls { 10.0 } else { 0.0 }).max(0.0));
                    for i in range {
                        if done_row(ui, i, &tab.done[i]) {
                            open.clone_from(&tab.done[i].dir);
                        }
                    }
                });
        });
}

/// What it's on, a count at the end of the line, and a bar.
fn step_lines(ui: &mut egui::Ui, tab: &Frames, step: &Step) {
    let (label, end, part) = match step {
        _ if tab.cancelling => ("Stopping\u{2026}".to_string(), String::new(), None),
        Step::Getting(pct) => {
            ("Getting ffmpeg, just this once".to_string(), format!("{pct}%"), Some(*pct as f32 / 100.0))
        }
        Step::Looking => ("Looking at what's there\u{2026}".to_string(), String::new(), None),
        Step::Asking { images, bytes } => {
            let text = format!("That's about {} images, roughly {}. Go ahead?", count(*images), size(*bytes));
            ui.add(egui::Label::new(RichText::new(text).color(TEXT()).size(12.5)).wrap());
            return;
        }
        Step::Video { at, of, name, images, part } => {
            let name = if *of > 1 { format!("{at} of {of}  \u{b7}  {name}") } else { name.clone() };
            (name, plural(*images, "image", "images"), *part)
        }
    };
    ui.horizontal(|ui| {
        let font = egui::FontId::proportional(12.0);
        let end_w = ui.painter().layout_no_wrap(end.clone(), font, Color32::PLACEHOLDER).size().x;
        let room = (ui.available_width() - end_w - 16.0).max(40.0);
        ui.scope(|ui| {
            ui.set_max_width(room);
            ui.add(egui::Label::new(RichText::new(label).color(MUTED()).size(12.0)).truncate());
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(end).color(MUTED()).size(12.0));
        });
    });
    ui.add_space(8.0);
    // A new bar for each video: easing back from full to empty looks wrong.
    let on = if let Step::Video { at, .. } = step { *at } else { 0 };
    progress_bar(ui, part, egui::Id::new("frames_progress").with((tab.runs, on)));
}

fn end_words(tab: &Frames, end: &End) -> (egui::ImageSource<'static>, Color32, String) {
    let images = tab.images();
    let from = tab.done.iter().filter(|e| e.images > 0).count() as u64;
    let made = format!("{} from {}", plural(images, "image", "images"), plural(from, "video", "videos"));
    let good = egui::include_image!("../../icons/check_circle.svg");
    let bad = egui::include_image!("../../icons/warning.svg");
    let info = egui::include_image!("../../icons/info.svg");
    match end {
        End::Failed(why) if images > 0 => (bad, tone(Tone::Bad), format!("{why} It saved {made}.")),
        End::Failed(why) => (bad, tone(Tone::Bad), why.clone()),
        End::Cancelled if images > 0 => (info, MUTED(), format!("Stopped. It saved {made}.")),
        End::Cancelled => (info, MUTED(), "Stopped. Nothing was saved.".to_string()),
        End::Finished if images == 0 => (bad, tone(Tone::Warn), "No images came out of it.".to_string()),
        End::Finished => (good, tone(Tone::Good), format!("Saved {made}.")),
    }
}

/// One finished video: its name and how many images it made. A click shows
/// them.
fn done_row(ui: &mut egui::Ui, i: usize, e: &Extracted) -> bool {
    let (rect, row) = ui.allocate_exact_size(egui::vec2(ui.available_width(), ROW_H), egui::Sense::click());
    let inner = rect.shrink2(egui::vec2(12.0, 0.0));
    if i > 0 {
        ui.painter().hline(inner.x_range(), rect.top(), egui::Stroke::new(1.0_f32, hairline()));
    }
    let shows = e.dir.is_some();
    if shows && row.contains_pointer() {
        ui.painter().rect_filled(rect.shrink2(egui::vec2(5.0, 2.0)), 8.0, TEXT().gamma_multiply(0.05));
    }
    let icon_c = egui::pos2(inner.left() + 8.0, rect.center().y);
    if e.problem.is_some() {
        alert_icon(ui, icon_c, tone(Tone::Warn));
    } else {
        egui::Image::new(egui::include_image!("../../icons/image.svg"))
            .tint(crate::theme::icon_tint(MUTED()))
            .paint_at(ui, egui::Rect::from_center_size(icon_c, egui::vec2(15.0, 15.0)));
    }
    let (status, colour) = match &e.problem {
        None => (plural(e.images, "image", "images"), MUTED()),
        Some(_) if e.images > 0 => (format!("{} \u{b7} Not all", plural(e.images, "image", "images")), tone(Tone::Warn)),
        Some(_) => ("Nothing saved".to_string(), tone(Tone::Warn)),
    };
    let status = ui.painter().layout_no_wrap(status, egui::FontId::proportional(11.5), colour);
    let right = inner.right() - status.size().x;
    ui.painter().galley(egui::pos2(right, rect.center().y - status.size().y / 2.0), status, colour);

    let left = inner.left() + 26.0;
    let mut job =
        egui::text::LayoutJob::simple_singleline(file_name(&e.video), egui::FontId::proportional(12.5), TEXT());
    job.wrap = egui::text::TextWrapping::truncate_at_width((right - 16.0 - left).max(40.0));
    let name = ui.painter().layout_job(job);
    ui.painter().galley(egui::pos2(left, rect.center().y - name.size().y / 2.0), name, TEXT());

    let mut tip = e.video.display().to_string();
    if let Some(why) = &e.problem {
        tip.push_str(&format!("\n{why}"));
    }
    if let Some(dir) = &e.dir {
        tip.push_str(&format!("\nIn {}\nClick to see them here.", dir.display()));
    }
    let row = row.on_hover_text(tip);
    shows && row.on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}

/// Show images on the left once there are some, and the main button on the
/// right: Extract Frames, Go Ahead when it asks, or Cancel.
fn footer(ui: &mut egui::Ui, tab: &mut Frames, submitted: bool, open: &mut Option<PathBuf>) {
    ui.horizontal(|ui| {
        ui.set_min_height(36.0);
        if tab.job.is_none() {
            let mut dirs = tab.done.iter().filter_map(|e| e.dir.as_ref());
            if let (Some(dir), None) = (dirs.next(), dirs.next())
                && pill(ui, "Show images", Pill::Outline, None, true).on_hover_text("See them in the browser").clicked()
            {
                *open = Some(dir.clone());
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            let asking = matches!(tab.step, Some(Step::Asking { .. })) && !tab.cancelling;
            if tab.job.is_none() || asking {
                let flashing = tab.start_flash.is_some();
                let label = if asking { "Go Ahead" } else { "Extract Frames" };
                let b = pill(ui, label, Pill::Accent, flashing.then_some(FLASH_GREEN), true);
                if (b.clicked() || (submitted && !asking)) && !flashing {
                    tab.start_flash = Some(Instant::now());
                }
            }
            if tab.job.is_some() {
                let flashing = tab.cancel_flash.is_some();
                let label = if tab.cancelling { "Stopping\u{2026}" } else { "Cancel" };
                let b = pill(ui, label, Pill::Outline, flashing.then_some(FLASH_RED), !tab.cancelling);
                if b.clicked() && !tab.cancelling && !flashing {
                    tab.cancel_flash = Some(Instant::now());
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slider::rig::Rig;

    struct Win {
        fonts: bool,
        scan: ScanState,
        advanced: bool,
    }

    /// The whole window, on a screen it fits.
    fn window(advanced: bool, showing: Option<&Path>) -> Rig<Win> {
        fn scene(ui: &mut egui::Ui, w: &mut Win) {
            if !w.fonts {
                let mut fonts = egui::FontDefinitions::default();
                let plain = fonts.families[&egui::FontFamily::Proportional].clone();
                fonts.families.insert(egui::FontFamily::Name("bold".into()), plain);
                ui.ctx().set_fonts(fonts);
                w.fonts = true;
                return;
            }
            super::super::show(ui.ctx(), &mut w.scan, w.advanced);
        }
        let mut scan = ScanState::default();
        scan.open_with(None, showing, Some(egui::pos2(900.0, 40.0)));
        let mut rig = Rig::new(Win { fonts: false, scan, advanced }, scene);
        rig.screen = egui::vec2(1000.0, 800.0);
        rig.idle();
        rig
    }

    fn click(rig: &mut Rig<Win>, text: &str) {
        let at = rig.texts(text);
        assert_eq!(at.len(), 1, "{text:?} is painted {} times", at.len());
        rig.click(at[0].center());
        // Its flash runs on the real clock.
        std::thread::sleep(FLASH + Duration::from_millis(20));
        rig.idle();
    }

    fn done(name: &str, images: u64, problem: Option<&str>) -> Note {
        let video = PathBuf::from("/v").join(name);
        let dir = (images > 0).then(|| video.with_extension("frames"));
        Note::Finished(Extracted { video, dir, images, problem: problem.map(str::to_string) })
    }

    #[test]
    fn the_tab_is_there_with_advanced_settings_only() {
        let mut rig = window(false, None);
        assert!(rig.texts("Video frames").is_empty());
        rig.state.advanced = true;
        rig.idle();
        click(&mut rig, "Video frames");
        assert_eq!(rig.texts("Extract Frames").len(), 1);
        // Switched off with it on show: back to the scan.
        rig.state.advanced = false;
        rig.idle();
        assert!(rig.texts("Extract Frames").is_empty() && rig.texts("Video frames").is_empty());
    }

    /// The video on show is the one it offers; an image isn't.
    #[test]
    fn the_video_on_show_is_offered() {
        let rig = window(true, Some(Path::new("/v/clip.mp4")));
        assert_eq!(rig.state.scan.frames.video, "/v/clip.mp4");
        assert_eq!(rig.state.scan.frames.source, Source::One);
        let mut rig = window(true, Some(Path::new("/v/photo.png")));
        assert_eq!((rig.state.scan.frames.video.as_str(), rig.state.scan.frames.source), ("", Source::Folder));
        // With nothing chosen, it says so and doesn't start.
        click(&mut rig, "Video frames");
        click(&mut rig, "Extract Frames");
        assert_eq!(rig.texts("Choose a folder first.").len(), 1);
        click(&mut rig, "One video");
        assert!(rig.texts("Choose a folder first.").is_empty(), "that was about the folder");
        click(&mut rig, "Extract Frames");
        assert_eq!(rig.texts("Choose a video first.").len(), 1);
        assert!(rig.state.scan.frames.job.is_none());
    }

    /// A long job asks, goes on when told to, and shows each video's images
    /// at a click on its row.
    #[test]
    fn asks_goes_on_and_lists_what_came_of_it() {
        let mut rig = window(true, None);
        click(&mut rig, "Video frames");
        let (job, tx, went) = Job::stand_in();
        rig.state.scan.frames.job = Some(job);
        tx.send(Note::Ask { images: 34_532, bytes: 14_000_000_000 }).unwrap();
        rig.idle();
        assert_eq!(rig.texts("That's about 34,532 images, roughly 14 GB. Go ahead?").len(), 1);
        assert!(went.try_recv().is_err());
        click(&mut rig, "Go Ahead");
        assert!(went.try_recv().is_ok());
        assert!(rig.texts("Go Ahead").is_empty() && rig.texts("Extract Frames").is_empty());

        tx.send(Note::Video { at: 1, of: 2, path: "/v/a.mp4".into() }).unwrap();
        tx.send(Note::Images { images: 1204, part: Some(0.4) }).unwrap();
        rig.idle();
        assert_eq!(rig.texts("1 of 2  \u{b7}  a.mp4").len(), 1);
        assert_eq!(rig.texts("1,204 images").len(), 1);
        tx.send(done("a.mp4", 1300, None)).unwrap();
        tx.send(done("b.mp4", 0, Some("Couldn't read this video"))).unwrap();
        tx.send(Note::Done(None)).unwrap();
        rig.idle();
        assert_eq!(rig.texts("Saved 1,300 images from 1 video.").len(), 1);
        assert_eq!(rig.texts("Nothing saved").len(), 1);
        // One without images opens nothing; the other does, and the window
        // makes way.
        click(&mut rig, "b.mp4");
        assert!(rig.state.scan.open && rig.state.scan.show_folder.is_none());
        click(&mut rig, "a.mp4");
        assert_eq!(rig.state.scan.show_folder, Some(PathBuf::from("/v/a.frames")));
        assert!(!rig.state.scan.open);
    }

    #[test]
    fn cancel_keeps_what_there_is() {
        let mut rig = window(true, None);
        click(&mut rig, "Video frames");
        let (job, tx, _went) = Job::stand_in();
        rig.state.scan.frames.job = Some(job);
        tx.send(Note::Video { at: 1, of: 1, path: "/v/a.mp4".into() }).unwrap();
        rig.idle();
        click(&mut rig, "Cancel");
        assert!(rig.state.scan.frames.job.as_ref().unwrap().cancelled());
        tx.send(done("a.mp4", 7, Some("Stopped"))).unwrap();
        tx.send(Note::Done(None)).unwrap();
        rig.idle();
        assert_eq!(rig.texts("Stopped. It saved 7 images from 1 video.").len(), 1);
        assert_eq!(rig.texts("7 images \u{b7} Not all").len(), 1);
        assert_eq!(rig.texts("Extract Frames").len(), 1, "ready for the next");
        // A worker that died says so.
        let (job, tx, _went) = Job::stand_in();
        rig.state.scan.frames.job = Some(job);
        drop(tx);
        rig.idle();
        assert!(matches!(&rig.state.scan.frames.end, Some(End::Failed(_))));
    }

    /// Through the window, with a real video and the ffmpeg on the PATH: a
    /// folder of two, one of them in a folder inside.
    #[test]
    #[ignore = "needs ffmpeg on the PATH, and videos in FRAMES_VIDEOS"]
    fn a_real_folder_through_the_window() {
        assert!(crate::frames::find_tool().is_some(), "or it would download one");
        let from = PathBuf::from(std::env::var("FRAMES_VIDEOS").expect("FRAMES_VIDEOS"));
        let dir = std::env::temp_dir().join(format!("clarity_frames_window_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("in")).unwrap();
        std::fs::copy(from.join("vfr.mp4"), dir.join("vfr.mp4")).unwrap();
        std::fs::copy(from.join("h264 bframes.mp4"), dir.join("in/h264 bframes.mp4")).unwrap();
        std::fs::copy(from.join("junk.mp4"), dir.join("junk.mp4")).unwrap();

        let mut rig = window(true, None);
        rig.state.scan.input_dir = dir.display().to_string();
        click(&mut rig, "Video frames");
        click(&mut rig, "Extract Frames");
        let began = Instant::now();
        while rig.state.scan.frames.job.is_some() && began.elapsed() < Duration::from_secs(40) {
            std::thread::sleep(Duration::from_millis(20));
            rig.idle();
        }
        let tab = &rig.state.scan.frames;
        let made: Vec<(String, u64)> = tab.done.iter().map(|e| (file_name(&e.video), e.images)).collect();
        assert_eq!(made, [("h264 bframes.mp4".into(), 120), ("junk.mp4".into(), 0), ("vfr.mp4".into(), 50)]);
        assert_eq!(rig.texts("Saved 170 images from 2 videos.").len(), 1, "{:?}", tab.end);
        assert!(dir.join("vfr_frames/vfr_000050.jpg").is_file());
        assert!(dir.join("in/h264 bframes_frames/h264 bframes_000120.jpg").is_file());
        assert!(!dir.join("junk_frames").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
