//! Notifications at the top of the window, in the middle: an oval each, as on
//! an Apple device. It says what is going on, how far it is and how long it
//! still takes, then that it's done, and stays until its ✕ is clicked.
//!
//! Whoever has something to say calls [`put`], from any thread; the app draws
//! them over everything each frame ([`show`]).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use eframe::egui::{self, Color32, RichText, Sense};

use crate::tag_manager::{medium, semibold};
use crate::theme::{ACCENT1, EDGE, FIELD, FIELD2, MUTED, PANEL, TEXT};

const WIDTH: f32 = 390.0;
/// As tall as an oval with its two lines is; a longer message makes it taller.
const HEIGHT: f32 = 58.0;
const PAD: f32 = 13.0;
/// The ring on its left, and the ✕ on its right.
const RING: f32 = 32.0;
const CLOSE: f32 = 26.0;
/// Under the app's top bar.
const TOP: f32 = 100.0;
/// Over it, where something else hangs under it.
const TOP_OVER: f32 = 14.0;
const GAP: f32 = 8.0;
/// How long it takes to come down into place.
const DROP_SECS: f64 = 0.22;
/// The lines a message gets before it ends in "…".
const NOTE_LINES: usize = 4;

const GREEN: Color32 = Color32::from_rgb(64, 180, 99);
const AMBER: Color32 = Color32::from_rgb(230, 160, 50);

/// How it stands.
#[derive(Clone)]
pub(crate) enum Look {
    /// Its turn is still to come.
    Waiting,
    /// On its way: the bytes gone so far, of how many.
    Sending { sent: Arc<AtomicU64>, total: u64 },
    Done,
    Failed,
}

struct Notice {
    /// Whose it is: putting it again changes it.
    key: String,
    title: String,
    /// What it says under the title (while sending: once all of it is gone).
    note: String,
    look: Look,
    /// Its ✕ was clicked while it was still going: it only comes back to say
    /// that something went wrong.
    closed: bool,
    pace: Pace,
    /// When it was first drawn.
    since: Option<f64>,
}

#[derive(Default)]
struct Notices(Vec<Notice>);

static NOTICES: Mutex<Notices> = Mutex::new(Notices(Vec::new()));

/// Say how `key`'s job stands: a new notification, or its one changed.
pub(crate) fn put(ctx: &egui::Context, key: &str, title: String, note: String, look: Look) {
    NOTICES.lock().unwrap_or_else(|e| e.into_inner()).put(key, title, note, look);
    ctx.request_repaint();
}

/// Take `key`'s away.
pub(crate) fn take_away(ctx: &egui::Context, key: &str) {
    NOTICES.lock().unwrap_or_else(|e| e.into_inner()).0.retain(|n| n.key != key);
    ctx.request_repaint();
}

/// Draw them. `taken`: something hangs under the top bar in the middle (the
/// assistant's card), so they go over the bar instead.
pub(crate) fn show(ctx: &egui::Context, taken: bool) {
    let top = if taken { TOP_OVER } else { TOP };
    NOTICES.lock().unwrap_or_else(|e| e.into_inner()).show(ctx, top);
}

/// What `key`'s says now: its title and what's under it.
#[cfg(test)]
pub(crate) fn said(key: &str) -> Option<(String, String)> {
    let all = NOTICES.lock().unwrap_or_else(|e| e.into_inner());
    all.0.iter().find(|n| n.key == key).map(|n| (n.title.clone(), n.note.clone()))
}

impl Notices {
    fn put(&mut self, key: &str, title: String, note: String, look: Look) {
        let Some(i) = self.0.iter().position(|n| n.key == key) else {
            let (closed, pace, since) = (false, Pace::default(), None);
            self.0.push(Notice { key: key.to_string(), title, note, look, closed, pace, since });
            return;
        };
        // Closed, it's gone for good once the job is through.
        if self.0[i].closed && matches!(look, Look::Done) {
            self.0.remove(i);
            return;
        }
        let n = &mut self.0[i];
        // (Asked for again, or gone wrong: it shows, closed or not.)
        if n.closed && matches!(look, Look::Waiting | Look::Failed) {
            (n.closed, n.since) = (false, None);
        }
        if matches!(look, Look::Waiting) {
            n.pace = Pace::default();
        }
        (n.title, n.note, n.look) = (title, note, look);
    }

    fn show(&mut self, ctx: &egui::Context, top: f32) {
        let now = ctx.input(|i| i.time);
        let screen = ctx.content_rect();
        let mut top = screen.top() + top;
        self.0.retain_mut(|n| {
            if n.closed {
                return true;
            }
            let since = *n.since.get_or_insert(now);
            let t = ((now - since) / DROP_SECS).clamp(0.0, 1.0) as f32;
            let ease = 1.0 - (1.0 - t).powi(3);
            if t < 1.0 {
                ctx.request_repaint();
            }
            let going = matches!(n.look, Look::Waiting | Look::Sending { .. });
            if going {
                // (The ring fills, and the time left counts down.)
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
            let (height, close) = n.draw(ctx, now, top - (1.0 - ease) * 26.0, ease);
            top += height + GAP;
            if close {
                n.closed = true;
            }
            // Still going, it's remembered that it was closed.
            !close || going
        });
    }
}

impl Notice {
    /// What's under its title now, and how much of it is done.
    fn says(&mut self, now: f64) -> (String, Option<f32>) {
        let Look::Sending { sent, total } = &self.look else { return (self.note.clone(), None) };
        let (sent, total) = (sent.load(Ordering::SeqCst).min(*total), (*total).max(1));
        let part = sent as f32 / total as f32;
        if sent >= total {
            return (self.note.clone(), Some(1.0));
        }
        let percent = format!("{}%", (part * 100.0) as u32);
        let left = self.pace.left(now, sent, total).map_or("working out how long it takes…".to_string(), in_words);
        (format!("{percent} · {left}"), Some(part))
    }

    /// Draw it with its top at `top`: how tall it is, and whether its ✕ was
    /// clicked.
    fn draw(&mut self, ctx: &egui::Context, now: f64, top: f32, opacity: f32) -> (f32, bool) {
        let screen = ctx.content_rect();
        let width = WIDTH.min(screen.width() - 24.0);
        let (note, part) = self.says(now);
        let left = screen.center().x - width / 2.0;
        let shown = egui::Area::new(egui::Id::new(("notice", &self.key)))
            .order(egui::Order::Foreground)
            .fixed_pos(egui::pos2(left, top))
            .show(ctx, |ui| {
                ui.set_opacity(opacity);
                let text_w = width - 2.0 * PAD - RING - 12.0 - CLOSE - 10.0;
                let title = {
                    let mut job =
                        egui::text::LayoutJob::simple(self.title.clone(), semibold(13.5), TEXT(), text_w);
                    (job.wrap.max_rows, job.wrap.break_anywhere) = (1, true);
                    ui.fonts_mut(|f| f.layout_job(job))
                };
                let said = {
                    let mut job = egui::text::LayoutJob::simple(note.clone(), medium(12.0), MUTED(), text_w);
                    job.wrap.max_rows = NOTE_LINES;
                    ui.fonts_mut(|f| f.layout_job(job))
                };
                let text_h = title.size().y + 2.0 + said.size().y;
                let height = HEIGHT.max(text_h + 2.0 * PAD);
                let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, height), Sense::hover());
                // (All the way round while it's two lines; a taller one keeps
                // the same ends.)
                let round = egui::CornerRadius::same((HEIGHT / 2.0) as u8);
                let shadow =
                    egui::epaint::Shadow { offset: [0, 8], blur: 26, spread: 0, color: Color32::from_black_alpha(120) };
                ui.painter().add(shadow.as_shape(rect, round));
                ui.painter().rect(rect, round, PANEL(), egui::Stroke::new(1.0_f32, EDGE()), egui::StrokeKind::Inside);

                let ring = egui::pos2(rect.left() + PAD + RING / 2.0, rect.center().y);
                self.mark(ui, ring, part);
                let x = rect.left() + PAD + RING + 12.0;
                let y = rect.center().y - text_h / 2.0;
                let under = y + title.size().y + 2.0;
                ui.painter().galley(egui::pos2(x, y), title.clone(), TEXT());
                ui.painter().galley(egui::pos2(x, under), said.clone(), MUTED());
                if title.elided || said.elided {
                    resp.on_hover_ui(|ui| {
                        ui.set_max_width(320.0);
                        ui.label(RichText::new(&self.title).strong());
                        ui.label(&note);
                    });
                }
                close_button(ui, egui::pos2(rect.right() - PAD - CLOSE / 2.0, rect.center().y), &self.key)
            });
        (shown.response.rect.height(), shown.inner)
    }

    /// The ring at `at` (`part` of it done) round an arrow up; a tick once
    /// it's done, a warning when it couldn't be.
    fn mark(&self, ui: &egui::Ui, at: egui::Pos2, part: Option<f32>) {
        let icon = |source: egui::ImageSource<'static>, size: f32, tint: Color32| {
            egui::Image::new(source)
                .tint(tint)
                .paint_at(ui, egui::Rect::from_center_size(at, egui::Vec2::splat(size)));
        };
        match self.look {
            Look::Done => icon(egui::include_image!("../icons/check_circle.svg"), 30.0, GREEN),
            Look::Failed => icon(egui::include_image!("../icons/warning.svg"), 28.0, AMBER),
            Look::Waiting | Look::Sending { .. } => {
                let radius = RING / 2.0 - 1.5;
                ui.painter().circle(at, radius, FIELD(), egui::Stroke::new(3.0_f32, FIELD2()));
                let sweep = part.unwrap_or(0.0) * std::f32::consts::TAU;
                if sweep > 0.01 {
                    let points: Vec<egui::Pos2> = (0..=48)
                        .map(|k| {
                            let a = sweep * (k as f32 / 48.0) - std::f32::consts::FRAC_PI_2;
                            at + radius * egui::vec2(a.cos(), a.sin())
                        })
                        .collect();
                    ui.painter().add(egui::Shape::line(points, egui::Stroke::new(3.0_f32, ACCENT1())));
                }
                icon(egui::include_image!("../icons/upload.svg"), 16.0, crate::theme::icon_tint(TEXT()));
            }
        }
    }
}

/// The ✕ at `at`. True when it's clicked.
fn close_button(ui: &egui::Ui, at: egui::Pos2, key: &str) -> bool {
    let rect = egui::Rect::from_center_size(at, egui::Vec2::splat(CLOSE));
    let resp = ui
        .interact(rect, egui::Id::new(("notice_close", key)), Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("Close");
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, "Close"));
    let fill = if resp.hovered() || resp.has_focus() { FIELD2() } else { FIELD() };
    ui.painter().circle_filled(at, CLOSE / 2.0, fill);
    egui::Image::new(egui::include_image!("../icons/close.svg"))
        .tint(crate::theme::icon_tint(if resp.hovered() { TEXT() } else { MUTED() }))
        .paint_at(ui, egui::Rect::from_center_size(at, egui::Vec2::splat(15.0)));
    resp.clicked()
}

/// How fast it has been going lately.
#[derive(Default)]
struct Pace(VecDeque<(f64, u64)>);

impl Pace {
    /// What counts as lately, and the least that says anything.
    const WINDOW: f64 = 8.0;
    const LEAST: f64 = 1.0;

    /// The seconds the rest takes, with `sent` of `total` gone at `now`.
    fn left(&mut self, now: f64, sent: u64, total: u64) -> Option<f64> {
        if self.0.back().is_none_or(|(at, _)| now - at >= 0.2) {
            self.0.push_back((now, sent));
        }
        while self.0.len() > 2 && self.0.front().is_some_and(|(at, _)| now - at > Self::WINDOW) {
            self.0.pop_front();
        }
        let (at, had) = *self.0.front()?;
        let (spent, went) = (now - at, sent.saturating_sub(had));
        if spent < Self::LEAST || went == 0 {
            return None;
        }
        Some(total.saturating_sub(sent) as f64 * spent / went as f64)
    }
}

/// "about 25 sec left".
fn in_words(secs: f64) -> String {
    match secs {
        s if s < 5.0 => "a few seconds left".to_string(),
        s if s <= 55.0 => format!("about {} sec left", (s / 5.0).ceil() * 5.0),
        s if s < 5400.0 => format!("about {} min left", (s / 60.0).ceil()),
        s => format!("about {} hours left", (s / 3600.0).round()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slider::rig::Rig;

    #[derive(Default)]
    struct View {
        fonts: bool,
        all: Notices,
    }

    fn rig() -> Rig<View> {
        let mut rig = Rig::new(View::default(), |ui: &mut egui::Ui, v: &mut View| {
            if !v.fonts {
                let mut fonts = egui::FontDefinitions::default();
                crate::tag_manager::add_fonts(&mut fonts);
                ui.ctx().set_fonts(fonts);
                v.fonts = true;
                return;
            }
            v.all.show(ui.ctx(), TOP);
        });
        rig.screen = egui::vec2(1200.0, 800.0);
        rig.idle();
        rig
    }

    fn sending(sent: u64, total: u64) -> (Arc<AtomicU64>, Look) {
        let sent = Arc::new(AtomicU64::new(sent));
        (sent.clone(), Look::Sending { sent, total })
    }

    /// The ✕ of the only one there is.
    fn close(rig: &mut Rig<View>) {
        let at = egui::pos2(600.0 + WIDTH / 2.0 - PAD - CLOSE / 2.0, TOP + HEIGHT / 2.0);
        rig.click(at);
        rig.idle();
    }

    /// It's in the middle of the window, at the top, under the top bar, and
    /// says how far it is; done, it stays until its ✕ is clicked.
    #[test]
    fn it_sits_in_the_middle_until_its_closed() {
        let mut rig = rig();
        let (sent, look) = sending(400, 1000);
        rig.state.all.put("a", "Uploading a cat".into(), "Almost there".into(), look);
        rig.idle();
        let title = rig.texts("Uploading a cat");
        assert_eq!(title.len(), 1);
        assert!(title[0].left() > 600.0 - WIDTH / 2.0 && title[0].right() < 600.0 + WIDTH / 2.0, "{title:?}");
        assert!(title[0].top() > TOP - 1.0 && title[0].bottom() < TOP + HEIGHT, "{title:?}");
        assert_eq!(rig.texts("40% · working out how long it takes…").len(), 1);

        // All of it gone, the other side is still at work.
        sent.store(1000, Ordering::SeqCst);
        rig.idle();
        assert_eq!(rig.texts("Almost there").len(), 1);

        rig.state.all.put("a", "Uploaded".into(), "It's there".into(), Look::Done);
        rig.idle();
        assert_eq!((rig.texts("Uploaded").len(), rig.texts("It's there").len()), (1, 1));
        close(&mut rig);
        assert!(rig.state.all.0.is_empty());
        assert!(rig.texts("Uploaded").is_empty());
    }

    /// Closed on the way it doesn't come back when it's done, but does when it
    /// went wrong, or when it's asked for again.
    #[test]
    fn closed_it_only_comes_back_for_trouble() {
        let mut rig = rig();
        for look in [Look::Done, Look::Failed, Look::Waiting] {
            rig.state.all.0.clear();
            rig.state.all.put("a", "Uploading".into(), String::new(), sending(1, 9).1);
            rig.idle();
            close(&mut rig);
            assert!(rig.texts("Uploading").is_empty());
            // (How far it is goes on changing meanwhile.)
            rig.state.all.put("a", "Uploading".into(), String::new(), sending(5, 9).1);
            rig.idle();
            assert!(rig.texts("Uploading").is_empty());
            let back = !matches!(look, Look::Done);
            rig.state.all.put("a", "News".into(), String::new(), look);
            rig.idle();
            assert_eq!(rig.texts("News").len(), usize::from(back));
        }
    }

    /// Two are under each other, and a long message makes its oval taller.
    #[test]
    fn they_stack() {
        let mut rig = rig();
        let why = "The other PC doesn't take LoRAs. Turn on \"LoRA uploads\" in its settings, or update the app there.";
        rig.state.all.put("a", "First".into(), why.into(), Look::Failed);
        rig.state.all.put("b", "Second".into(), "Waiting".into(), Look::Waiting);
        rig.idle();
        let (note, second) = (rig.texts(why)[0], rig.texts("Second")[0]);
        assert!(note.height() > 25.0, "it wraps: {note:?}");
        assert!(note.bottom() + PAD + GAP <= second.top(), "{note:?} {second:?}");
    }

    #[test]
    fn the_time_left_goes_by_how_fast_it_goes() {
        let mut pace = Pace::default();
        assert_eq!(pace.left(0.0, 0, 1000), None);
        assert_eq!(pace.left(0.5, 50, 1000), None, "too soon to say");
        assert_eq!(pace.left(2.0, 200, 1000), Some(8.0));
        // Slower since: what counts is lately.
        for t in 3..=20 {
            pace.left(f64::from(t), 200 + 10 * (t as u64 - 2), 1000);
        }
        let left = pace.left(21.0, 390, 1000).unwrap();
        assert!((left - 61.0).abs() < 3.0, "{left}");
        // Standing still for as long, it can't be said.
        for t in 22..=31 {
            pace.left(f64::from(t), 390, 1000);
        }
        assert_eq!(pace.left(32.0, 390, 1000), None);

        for (secs, words) in [
            (2.0, "a few seconds left"),
            (21.0, "about 25 sec left"),
            (58.0, "about 1 min left"),
            (130.0, "about 3 min left"),
            (7300.0, "about 2 hours left"),
        ] {
            assert_eq!(in_words(secs), words);
        }
    }
}
