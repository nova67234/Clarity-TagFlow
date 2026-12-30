//! The small window the program is when it can't be the app yet: finishing a
//! move of the app's files, or asking for the drive they're on.

use std::path::PathBuf;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;

use eframe::egui;

use super::files::Progress;
use super::{FOLDER, First, LATER, Plan, Stage, files, has_files, open_app, switch};
use crate::download::{Way, transfer_indicator};
use crate::settings::{accent_button, bold, button};
use crate::theme::{ACCENT1, MUTED, TEXT};

const SIZE: egui::Vec2 = egui::vec2(520.0, 300.0);

/// Show it until the app can start (which it then does), or it's closed.
pub(super) fn show(home: PathBuf, first: First) {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size(SIZE)
            .with_resizable(false)
            .with_maximize_button(false)
            .with_icon(crate::load_app_icon()),
        renderer: eframe::Renderer::Glow,
        centered: true,
        persist_window: false,
        // Not in the app's own folder, as that's what's changing. (Nothing is
        // ever saved there.)
        persistence_path: Some(std::env::temp_dir().join("clarity_tagflow_move.ron")),
        ..Default::default()
    };
    let _ = eframe::run_native(
        FOLDER,
        options,
        Box::new(|cc| {
            egui_extras::install_image_loaders(&cc.egui_ctx);
            crate::install_fallback_fonts(&cc.egui_ctx);
            crate::apply_theme(&cc.egui_ctx);
            Ok(Box::new(Window::new(home, first, &cc.egui_ctx)))
        }),
    );
}

pub(super) struct Window {
    home: PathBuf,
    pub(super) step: Step,
}

pub(super) enum Step {
    Switching { progress: Arc<Progress>, ended: Receiver<Result<(), String>> },
    Failed(String),
    /// The folder that isn't there, and what's wrong with the one picked instead.
    Missing(PathBuf, Option<String>),
    /// The app can start, told this.
    Open(&'static [&'static str]),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Click {
    Retry,
    /// Open the app with its files where they are.
    Later,
    Find,
    /// Begin anew on this PC.
    Fresh,
}

impl Window {
    pub(super) fn new(home: PathBuf, first: First, ctx: &egui::Context) -> Window {
        let step = match first {
            First::Switch(plan) => begin(&home, plan, ctx),
            First::Missing(place) => Step::Missing(place, None),
        };
        Window { home, step }
    }

    /// Go on once the switch is through.
    pub(super) fn tick(&mut self) {
        if let Step::Switching { ended, .. } = &self.step {
            match ended.try_recv() {
                Ok(Ok(())) => self.step = Step::Open(&[]),
                Ok(Err(why)) => self.step = Step::Failed(why),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => self.step = Step::Failed("Something went wrong.".into()),
            }
        }
    }

    pub(super) fn act(&mut self, click: Click, ctx: &egui::Context) {
        match (click, &mut self.step) {
            (Click::Retry, Step::Failed(_)) => {
                self.step = match Plan::read(&self.home) {
                    Some(plan) => begin(&self.home, plan, ctx),
                    None => Step::Open(&[]),
                };
            }
            (Click::Retry, Step::Missing(place, _)) => {
                if place.is_dir() {
                    self.step = Step::Open(&[]);
                }
            }
            (Click::Later, _) => self.step = Step::Open(&[LATER]),
            (Click::Find, Step::Missing(..)) => {
                if let Some(folder) = rfd::FileDialog::new().set_title("Where the app's files are").pick_folder() {
                    self.found(folder);
                }
            }
            (Click::Fresh, Step::Missing(_, wrong)) => match files::unlink(&self.home) {
                Ok(()) => {
                    // (Nor is there anything to finish, then.)
                    Plan::done(&self.home);
                    self.step = Step::Open(&[]);
                }
                Err(e) => *wrong = Some(format!("That didn't work: {e}")),
            },
            _ => {}
        }
    }

    /// The user says the files are in `folder` (or the folder of theirs in it).
    pub(super) fn found(&mut self, folder: PathBuf) {
        let Step::Missing(_, wrong) = &mut self.step else { return };
        let Some(folder) = [folder.join(FOLDER), folder].into_iter().find(|f| has_files(f)) else {
            *wrong = Some("Clarity TagFlow's files aren't in that folder.".into());
            return;
        };
        let linked = files::unlink(&self.home).and_then(|()| files::link(&self.home, &folder));
        match linked {
            Ok(()) => {
                // An old copy that's still to go has to know them there.
                if let Some(mut plan) = Plan::read(&self.home).filter(|p| p.stage == Stage::Cleaning) {
                    plan.to = folder;
                    let _ = plan.save(&self.home);
                }
                self.step = Step::Open(&[]);
            }
            Err(e) => *wrong = Some(format!("That didn't work: {e}")),
        }
    }
}

/// Make the switch, on a thread of its own.
fn begin(home: &std::path::Path, mut plan: Plan, ctx: &egui::Context) -> Step {
    let (tell, ended) = mpsc::channel();
    let progress = Arc::new(Progress::default());
    let (ours, home, ctx) = (progress.clone(), home.to_path_buf(), ctx.clone());
    std::thread::spawn(move || {
        let _awake = crate::train::runs::KeepAwake::new();
        // (It has files open.)
        #[cfg(not(test))]
        crate::link::background::stop_running();
        let _ = tell.send(switch(&home, &mut plan, &ours));
        ctx.request_repaint();
    });
    Step::Switching { progress, ended }
}

impl eframe::App for Window {
    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.tick();
        if let Step::Open(args) = self.step {
            open_app(args);
            // Closed for good: nothing is left to do here.
            std::process::exit(0);
        }
        // Not half way through.
        if matches!(self.step, Step::Switching { .. }) && ctx.input(|i| i.viewport().close_requested()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        }
        let click = draw(ui, &self.step);
        if let Some(click) = click {
            self.act(click, &ctx);
        }
    }
}

pub(super) fn draw(ui: &mut egui::Ui, step: &Step) -> Option<Click> {
    let mut click = None;
    let mut buttons: &[(&str, Click)] = &[];
    ui.painter().rect_filled(ui.max_rect(), 0.0, crate::theme::PANEL());
    ui.vertical_centered(|ui| {
        ui.set_max_width(SIZE.x - 72.0);
        let title = |ui: &mut egui::Ui, text: &str| {
            ui.label(egui::RichText::new(text).color(TEXT()).font(bold(19.0)));
            ui.add_space(8.0);
        };
        let line = |ui: &mut egui::Ui, text: &str| {
            ui.label(egui::RichText::new(text).color(MUTED()).size(13.0));
        };
        match step {
            Step::Switching { progress, .. } => {
                ui.add_space(44.0);
                transfer_indicator(ui, Way::Up, 72.0, true, false);
                ui.add_space(10.0);
                let percent = format!("{}%", (progress.part() * 100.0) as u32);
                ui.label(egui::RichText::new(percent).color(ACCENT1()).font(bold(18.0)));
                ui.add_space(12.0);
                let cleaning = progress.cleaning.load(Relaxed);
                title(ui, if cleaning { "Deleting the old copy" } else { "Finishing the move" });
                line(ui, "Clarity TagFlow opens by itself when it's done.");
            }
            Step::Failed(why) => {
                ui.add_space(40.0);
                title(ui, "The move couldn't be finished");
                line(ui, why);
                ui.add_space(6.0);
                line(ui, "Your files are still where they were.");
                buttons = &[("Try again", Click::Retry), ("Open the app anyway", Click::Later)];
            }
            Step::Missing(place, wrong) => {
                ui.add_space(30.0);
                title(ui, "Your files' drive isn't there");
                line(ui, &format!("Clarity TagFlow's files are in {}. Plug that drive in and try again.", place.display()));
                ui.add_space(6.0);
                line(
                    ui,
                    "If its letter changed, find the folder. Starting fresh sets the app up as new on this PC, and \
                     leaves what's on the other drive alone.",
                );
                if let Some(wrong) = wrong {
                    ui.add_space(6.0);
                    ui.label(egui::RichText::new(wrong).color(egui::Color32::from_rgb(230, 110, 100)).size(13.0));
                }
                buttons =
                    &[("Try again", Click::Retry), ("Find the folder…", Click::Find), ("Start fresh", Click::Fresh)];
            }
            Step::Open(_) => {}
        }
        ui.add_space(22.0);
        // Side by side, in the middle: as wide as last frame.
        let id = ui.id().with("buttons");
        let wide = ui.data(|d| d.get_temp::<f32>(id)).unwrap_or(0.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            ui.add_space(((ui.available_width() - wide) / 2.0).max(0.0));
            let left = ui.cursor().left();
            for (i, (label, what)) in buttons.iter().enumerate() {
                let clicked = if i == 0 { accent_button(ui, label) } else { button(ui, label) }.clicked();
                if clicked {
                    click = Some(*what);
                }
            }
            let now = (ui.min_rect().right() - left).max(0.0);
            if (now - wide).abs() > 0.5 {
                ui.data_mut(|d| d.insert_temp(id, now));
                ui.ctx().request_repaint();
            }
        });
    });
    click
}
