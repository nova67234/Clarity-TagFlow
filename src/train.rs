//! AI Training (Settings → AI Training): LoRA trainer with automatic Link
//! multi-PC VRAM routing and live visual quality previews.
//!
//! - **Krea 2 first**: trains on Krea 2 RAW (`musubi-tuner`, `krea2_shift`,
//!   anti-crunch boundary exclusion) so finished LoRAs render cleanly on
//!   Krea 2 Turbo in Clarity TagFlow's Generate tab. Z-Image (base) is the
//!   second model the same trainer is driven for.
//! - **Link auto-VRAM**: when this PC doesn't have enough VRAM (< 12 GB) — or
//!   when "Most VRAM" mode is selected — automatically probes paired Link PCs,
//!   picks whichever computer has the most VRAM, uploads the dataset over the
//!   encrypted Link session, streams live progress, preview PNGs and
//!   checkpoints back, and saves the finished LoRA locally into ComfyUI's
//!   `models/loras/`.
//! - **Live preview & health verdict**: displays Step 0 (baseline) vs. live
//!   checkpoints side-by-side with automated quality/overfitting checks so you
//!   can tell at a glance if training is turning out great or needs adjustment.
//! - **Runs are kept**: every run's previews, loss curve and checkpoints stay
//!   on disk ([`runs`]) and can be looked at again, any checkpoint saved as a
//!   LoRA of its own, and a run carried on from any of them.

pub(crate) mod dataset;
pub(crate) mod gpu;
pub(crate) mod health;
pub(crate) mod krea2;
pub(crate) mod runs;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use eframe::egui;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::theme::{EDGE, MUTED, PANEL, TEXT};
use dataset::{DatasetScan, DatasetSource};
use gpu::{LocalGpu, MIN_KREA2_VRAM_LABEL};
use health::{BaselineStamp, HealthGrade, HealthReport, PreviewMetrics, PromptRole};
use krea2::{BaseModel, EngineEvent, InstallStatus, Krea2JobConfig, Optimizer, RunFor, RunSource, SetupPlan, TrainPreset};
use runs::{Checkpoint, RunInfo, RunStatus};

const GREEN: egui::Color32 = egui::Color32::from_rgb(46, 160, 67);
const AMBER: egui::Color32 = egui::Color32::from_rgb(214, 150, 40);
const RED: egui::Color32 = egui::Color32::from_rgb(210, 70, 70);
const BLUE: egui::Color32 = egui::Color32::from_rgb(76, 142, 232);

/// How AI Training chooses where to execute a job.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum ComputeMode {
    /// Train locally if this PC has a 12 GB+ card; otherwise automatically pick
    /// whichever paired Link computer has the most VRAM.
    #[default]
    Auto,
    /// Always use whichever machine (this PC or any paired Link PC) has the most VRAM.
    MostVram,
    /// Always train locally on this PC.
    LocalOnly,
    /// Always train on a specific paired Link PC (`preferred_host_key`).
    SpecificLink,
}

impl ComputeMode {
    fn label(self) -> &'static str {
        match self {
            ComputeMode::Auto => "Auto",
            ComputeMode::MostVram => "Most VRAM",
            ComputeMode::LocalOnly => "This PC",
            ComputeMode::SpecificLink => "Link PC",
        }
    }
}

/// Persistent settings for Settings → AI Training (stored on `Settings`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainSettings {
    pub dataset_folder: String,
    /// Train on the images in the folder's own folders too.
    pub include_subfolders: bool,
    pub compute_mode: ComputeMode,
    /// Hex identity key of the Link host picked in `ComputeMode::SpecificLink`.
    pub preferred_host_key: String,
    pub job: Krea2JobConfig,
}

impl Default for TrainSettings {
    fn default() -> Self {
        Self {
            dataset_folder: String::new(),
            include_subfolders: false,
            compute_mode: ComputeMode::Auto,
            preferred_host_key: String::new(),
            job: Krea2JobConfig::default(),
        }
    }
}

impl TrainSettings {
    /// The images the next run trains on.
    fn source(&self) -> DatasetSource {
        DatasetSource { dir: PathBuf::from(self.dataset_folder.trim()), include_subfolders: self.include_subfolders }
    }
}

/// Resolved execution target for the next training run.
#[derive(Clone, Debug)]
enum ResolvedTarget {
    Local(LocalGpu),
    Remote(crate::link::TrainingHost),
    Unavailable(String),
}

/// One generated preview image captured during the current or last run.
#[derive(Clone, Debug)]
struct PreviewSnapshot {
    step: u32,
    role: PromptRole,
    path: PathBuf,
    metrics: PreviewMetrics,
}

/// A preview picture on its way to the screen.
enum PreviewTex {
    /// Being decoded on a background thread.
    Loading,
    Ready(egui::TextureHandle),
    /// Couldn't be read: not tried again every frame.
    Failed,
}

/// Runs its closure when dropped, so cleanup happens on every way out of a
/// function (each early `?` return included).
struct OnDrop<F: FnMut()>(F);

impl<F: FnMut()> Drop for OnDrop<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

/// Messages sent from background setup / training / Link scan threads to the UI.
enum WorkerMsg {
    ScanDone(Vec<crate::link::TrainingHost>),
    /// The training folder was read (off the UI thread).
    DatasetScanned {
        source: DatasetSource,
        scan: DatasetScan,
    },
    /// A preview picture was decoded (off the UI thread); `None` when it couldn't be.
    PreviewDecoded {
        path: PathBuf,
        image: Option<egui::ColorImage>,
    },
    SetupStage(String),
    SetupLog(String),
    SetupDone(Result<(), String>),
    RunStage(String),
    RunLog(String),
    RunProgress {
        step: u32,
        total_steps: u32,
        loss: Option<f32>,
        secs_per_step: Option<f32>,
    },
    RunPreview {
        /// Which run (or look at a past run) it belongs to: one that has
        /// since been replaced on screen is dropped.
        epoch: u64,
        step: u32,
        role: PromptRole,
        path: PathBuf,
        metrics: PreviewMetrics,
        stamp: BaselineStamp,
    },
    RunCheckpoint(Checkpoint),
    RunDone(Result<RunOutcome, String>),
    /// The runs kept on disk were listed.
    RunsListed(Vec<RunInfo>),
    /// A past run's loss curve was read (its previews follow one by one).
    RunLoaded {
        epoch: u64,
        losses: Vec<(u32, f32)>,
    },
    /// A checkpoint was saved as a LoRA of its own (or couldn't be).
    CheckpointInstalled(Result<PathBuf, String>),
    /// The images that still need a caption were listed.
    CaptionList(Result<Vec<PathBuf>, String>),
}

#[derive(Clone, Debug)]
struct RunOutcome {
    final_lora: Option<PathBuf>,
    /// The step `final_lora` was saved at.
    final_step: u32,
    installed_to_comfy: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    ran_on: String,
}

/// The run on screen — training now, just ended, or opened from Past runs:
/// what carrying it on needs to know.
#[derive(Clone, Debug)]
struct ShownRun {
    /// The job as that run was given it.
    job: Krea2JobConfig,
    dataset: DatasetSource,
    /// A Link PC trained it.
    remote: bool,
}

/// A run about to be started from a checkpoint of the run on screen.
#[derive(Clone, Debug)]
struct CarryOn {
    job: Krea2JobConfig,
    from: Checkpoint,
    dataset: DatasetSource,
    /// The folder (name) of the run the checkpoint is from.
    continued_from: String,
    /// The run had finished: this trains it further than it was set to go.
    extends: bool,
}

/// Captions being written by the chat model, one image at a time.
struct CaptionJob {
    images: Vec<PathBuf>,
    next: usize,
    /// The image being described, and the model's answer on its way.
    current: Option<(PathBuf, crate::llm::OneShot)>,
    written: usize,
    failed: usize,
    /// Failures in a row: a model that can't answer isn't asked forty times.
    failed_in_a_row: usize,
    last_error: String,
    brief: String,
}

/// Live runtime state for AI Training (owned by `ViewerApp`, ticked every frame).
pub struct TrainState {
    local_gpu: LocalGpu,
    install: InstallStatus,
    /// The model `install` is the files of.
    install_base: BaseModel,
    last_hw_check: Option<Instant>,
    /// What is installed has been read once (while the first GPU reading is
    /// still awaited, it isn't read again every frame).
    install_read: bool,
    /// Link PCs discovered/probed on the LAN, sorted by VRAM descending.
    link_hosts: Vec<crate::link::TrainingHost>,
    scanning_links: bool,
    scanned_once: bool,
    /// The training folder as last read from disk — on a background thread,
    /// when the folder changes and every few seconds while the tab is open
    /// (captions get added) — and what to say about it for the trigger word
    /// typed, worked out from that reading alone.
    dataset_source: DatasetSource,
    dataset_scan: Option<DatasetScan>,
    dataset_scanning: bool,
    dataset_scanned_at: Option<Instant>,
    dataset_warning: Option<(String, Option<String>)>,
    /// Captions being written, and how the last round went.
    caption: Option<CaptionJob>,
    caption_listing: bool,
    /// What the chat model is told for the round being listed.
    caption_brief: String,
    caption_note: Option<Result<String, String>>,
    /// UI disclosures.
    advanced_open: bool,
    logs_open: bool,
    lightbox_open: bool,
    /// Active setup worker.
    setup_running: bool,
    setup_stage: String,
    setup_cancel: Arc<AtomicBool>,
    setup_error: Option<String>,
    /// Active training run.
    running: bool,
    run_cancel: Arc<AtomicBool>,
    running_on: String,
    stage: String,
    step: u32,
    total_steps: u32,
    secs_per_step: Option<f32>,
    losses: Vec<(u32, f32)>,
    logs: Vec<String>,
    /// Live previews & automated quality evaluator.
    previews: Vec<PreviewSnapshot>,
    baseline_stamps: [Option<BaselineStamp>; 3],
    baseline_metrics: [Option<PreviewMetrics>; 3],
    latest_metrics: [Option<PreviewMetrics>; 3],
    health: HealthReport,
    selected_step: Option<u32>,
    selected_role: PromptRole,
    textures: HashMap<PathBuf, PreviewTex>,
    /// Counts the runs (and looks at past runs) put on screen.
    view_epoch: u64,
    /// The run on screen, when it is known well enough to carry on.
    shown: Option<ShownRun>,
    /// Saved checkpoints & final installed LoRA.
    checkpoints: Vec<Checkpoint>,
    /// The checkpoint picked in the list (its file).
    checkpoint_pick: Option<PathBuf>,
    installing_checkpoint: bool,
    checkpoint_note: Option<Result<String, String>>,
    last_outcome: Option<RunOutcome>,
    error: Option<String>,
    /// The runs kept on disk, newest first.
    runs: Vec<RunInfo>,
    runs_listing: bool,
    /// Leftovers were tidied and the runs listed, once, when the app started.
    runs_started: bool,
    /// The run whose Delete was clicked once (a second click deletes it).
    confirm_delete: Option<PathBuf>,
    history_note: Option<String>,
    /// For the app's status line: a run or a setup just ended.
    pub(crate) notice: Option<String>,
    /// The window's close button was clicked while something was running.
    close_asked: bool,
    close_confirmed: bool,
    /// Shared channel from background workers.
    tx: mpsc::Sender<WorkerMsg>,
    rx: mpsc::Receiver<WorkerMsg>,
}

impl Default for TrainState {
    fn default() -> Self {
        Self::new()
    }
}

impl TrainState {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            local_gpu: LocalGpu::default(),
            install: InstallStatus::default(),
            install_base: BaseModel::Krea2,
            last_hw_check: None,
            install_read: false,
            link_hosts: Vec::new(),
            scanning_links: false,
            scanned_once: false,
            dataset_source: DatasetSource::default(),
            dataset_scan: None,
            dataset_scanning: false,
            dataset_scanned_at: None,
            dataset_warning: None,
            caption: None,
            caption_listing: false,
            caption_brief: String::new(),
            caption_note: None,
            advanced_open: false,
            logs_open: false,
            lightbox_open: false,
            setup_running: false,
            setup_stage: String::new(),
            setup_cancel: Arc::new(AtomicBool::new(false)),
            setup_error: None,
            running: false,
            run_cancel: Arc::new(AtomicBool::new(false)),
            running_on: String::new(),
            stage: String::new(),
            step: 0,
            total_steps: 0,
            secs_per_step: None,
            losses: Vec::new(),
            logs: Vec::new(),
            previews: Vec::new(),
            baseline_stamps: [None, None, None],
            baseline_metrics: [None, None, None],
            latest_metrics: [None, None, None],
            health: HealthReport::default(),
            selected_step: None,
            selected_role: PromptRole::Subject,
            textures: HashMap::new(),
            view_epoch: 0,
            shown: None,
            checkpoints: Vec::new(),
            checkpoint_pick: None,
            installing_checkpoint: false,
            checkpoint_note: None,
            last_outcome: None,
            error: None,
            runs: Vec::new(),
            runs_listing: false,
            runs_started: false,
            confirm_delete: None,
            history_note: None,
            notice: None,
            close_asked: false,
            close_confirmed: false,
            tx,
            rx,
        }
    }

    /// Whether the comparison window is up (it takes Escape before Settings does).
    pub(crate) fn comparing(&self) -> bool {
        self.lightbox_open && !self.previews.is_empty()
    }

    /// Whether closing the app now would cut a run or a setup short — and the
    /// user hasn't yet said that is what they want.
    pub(crate) fn holds_close(&self) -> bool {
        (self.running || self.setup_running) && !self.close_confirmed
    }

    /// The window's close button was clicked while [`Self::holds_close`]: ask.
    pub(crate) fn ask_before_closing(&mut self) {
        self.close_asked = true;
    }

    /// The app is closing: stop what is running and give it a few seconds to
    /// end the trainer, tidy its folder and write down how the run ended. (A
    /// run that doesn't make it in time is tidied the next time the app starts.)
    pub(crate) fn on_exit(&mut self) {
        if !self.running && !self.setup_running {
            return;
        }
        self.run_cancel.store(true, Ordering::SeqCst);
        self.setup_cancel.store(true, Ordering::SeqCst);
        let give_up = Instant::now() + Duration::from_secs(8);
        while (self.running || self.setup_running) && Instant::now() < give_up {
            match self.rx.recv_timeout(Duration::from_millis(100)) {
                Ok(WorkerMsg::RunDone(_)) => self.running = false,
                Ok(WorkerMsg::SetupDone(_)) => self.setup_running = false,
                Ok(_) => {}
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    }

    /// Sidebar status dot for Settings → AI Training (no icons — matches Updates).
    pub(crate) fn tab_dot(&self) -> crate::settings::TabDot {
        if self.error.is_some()
            || self.setup_error.is_some()
            || (self.running && self.health.grade == HealthGrade::NeedsAttention)
        {
            crate::settings::TabDot::Alert
        } else if self.running || self.setup_running || self.caption.is_some() {
            crate::settings::TabDot::Active
        } else {
            crate::settings::TabDot::None
        }
    }

    /// Drain worker events every frame so training & live previews stay updated
    /// even when the Settings window is closed and reopened.
    pub fn tick(&mut self, ctx: &egui::Context) {
        if !self.runs_started {
            self.runs_started = true;
            self.list_runs(ctx, true);
        }
        let mut changed = false;
        while let Ok(msg) = self.rx.try_recv() {
            changed = true;
            match msg {
                WorkerMsg::ScanDone(hosts) => {
                    self.link_hosts = hosts;
                    self.scanning_links = false;
                }
                WorkerMsg::DatasetScanned { source, scan } => {
                    self.dataset_scanning = false;
                    // A reading of a folder that has since been changed is
                    // dropped; the new folder gets its own.
                    if source == self.dataset_source {
                        self.dataset_scan = Some(scan);
                        self.dataset_scanned_at = Some(Instant::now());
                        self.dataset_warning = None;
                    }
                }
                WorkerMsg::PreviewDecoded { path, image } => {
                    // Only pictures still wanted (a new run clears the map).
                    if matches!(self.textures.get(&path), Some(PreviewTex::Loading)) {
                        let tex = match image {
                            Some(img) => PreviewTex::Ready(ctx.load_texture(
                                format!("train_prev_{}", path.display()),
                                img,
                                egui::TextureOptions::LINEAR,
                            )),
                            None => PreviewTex::Failed,
                        };
                        self.textures.insert(path, tex);
                    }
                }
                WorkerMsg::SetupStage(s) => {
                    self.setup_stage = s;
                }
                WorkerMsg::SetupLog(l) => self.push_log(l),
                WorkerMsg::SetupDone(res) => {
                    self.setup_running = false;
                    self.install = krea2::inspect_install_for(self.install_base);
                    match res {
                        Ok(()) => {
                            self.setup_error = None;
                            self.setup_stage = format!("{} trainer is ready", self.install_base.label());
                            self.announce(ctx, format!("{} trainer is ready", self.install_base.label()));
                        }
                        // Cancel is the user's own doing, not an error to report.
                        Err(_) if self.setup_cancel.load(Ordering::SeqCst) => {
                            self.setup_error = None;
                            self.setup_stage = "Setup cancelled — downloads resume where they stopped".into();
                        }
                        Err(e) => {
                            self.announce(ctx, "Training setup stopped with an error".into());
                            self.setup_error = Some(e);
                        }
                    }
                }
                WorkerMsg::RunStage(s) => {
                    self.stage = s;
                }
                WorkerMsg::RunLog(l) => self.push_log(l),
                WorkerMsg::RunProgress { step, total_steps, loss, secs_per_step } => {
                    self.step = step;
                    if total_steps > 0 {
                        self.total_steps = total_steps;
                    }
                    if let Some(l) = loss {
                        if self.losses.last().is_none_or(|(prev_s, _)| *prev_s != step) {
                            self.losses.push((step, l));
                            if self.losses.len() > 600 {
                                self.losses.remove(0);
                            }
                        } else if let Some(last) = self.losses.last_mut() {
                            last.1 = l;
                        }
                    }
                    if secs_per_step.is_some() {
                        self.secs_per_step = secs_per_step;
                    }
                    self.recompute_health();
                }
                WorkerMsg::RunPreview { epoch, step, role, path, metrics, stamp } => {
                    if epoch != self.view_epoch {
                        continue;
                    }
                    let r_idx = role_index(role);
                    let mut m = metrics;
                    if step == 0 {
                        self.baseline_stamps[r_idx] = Some(stamp);
                        self.baseline_metrics[r_idx] = Some(m.clone());
                    } else if m.delta_vs_baseline.is_none()
                        && let Some(base) = self.baseline_stamps[r_idx].as_ref()
                        && base.rgb.len() == stamp.rgb.len()
                        && !base.rgb.is_empty()
                    {
                        let diff: f64 = stamp
                            .rgb
                            .iter()
                            .zip(base.rgb.iter())
                            .map(|(&a, &b)| (a as f64 - b as f64).abs() / 255.0)
                            .sum();
                        m.delta_vs_baseline = Some((diff / stamp.rgb.len() as f64) as f32);
                    }
                    if step > 0 {
                        self.latest_metrics[r_idx] = Some(m.clone());
                    }
                    // One picture per step and prompt: the trainer samples a
                    // second time when a step also ends an epoch.
                    self.previews.retain(|p| !(p.step == step && p.role == role));
                    self.previews.push(PreviewSnapshot { step, role, path, metrics: m });
                    self.previews.sort_by_key(|p| (p.step, role_index(p.role)));
                    self.selected_step = Some(step);
                    self.recompute_health();
                }
                WorkerMsg::RunCheckpoint(saved) => {
                    if !self.checkpoints.iter().any(|c| c.path == saved.path) {
                        self.checkpoints.push(saved);
                        self.checkpoints.sort_by_key(|c| (c.step, c.is_final));
                    }
                }
                WorkerMsg::RunDone(res) => {
                    self.running = false;
                    let name = self.shown.as_ref().map(|s| s.job.clean_name()).unwrap_or_default();
                    match res {
                        Ok(outcome) => {
                            self.error = None;
                            let stopped = self.run_cancel.load(Ordering::SeqCst);
                            self.stage = match (&outcome.installed_to_comfy, stopped) {
                                (Some(_), false) => "Finished — LoRA saved to ComfyUI's LoRAs".into(),
                                (Some(_), true) => "Stopped — latest checkpoint saved as the LoRA".into(),
                                (None, false) => "Finished".into(),
                                (None, true) => "Stopped".into(),
                            };
                            self.announce(
                                ctx,
                                match (stopped, outcome.installed_to_comfy.is_some()) {
                                    (true, _) => format!("Training stopped — {name} kept its latest checkpoint"),
                                    (false, true) => format!("Training finished — {name} is ready in Generate"),
                                    (false, false) => format!("Training finished — {name}"),
                                },
                            );
                            // The finished LoRA is the last of the checkpoints.
                            if let Some(path) = &outcome.final_lora
                                && !self.checkpoints.iter().any(|c| &c.path == path)
                            {
                                self.checkpoints.push(Checkpoint { step: outcome.final_step, path: path.clone(), is_final: true });
                            }
                            self.last_outcome = Some(outcome);
                            self.recompute_health();
                        }
                        // Stop is the user's own doing, not an error to report.
                        Err(_) if self.run_cancel.load(Ordering::SeqCst) => {
                            self.error = None;
                            self.stage = "Stopped".into();
                        }
                        Err(e) => {
                            self.announce(ctx, format!("Training {name} stopped with an error"));
                            self.error = Some(e);
                            self.stage = "Stopped".into();
                        }
                    }
                    self.list_runs(ctx, false);
                }
                WorkerMsg::RunsListed(runs) => {
                    self.runs_listing = false;
                    self.runs = runs;
                }
                WorkerMsg::RunLoaded { epoch, losses } => {
                    if epoch == self.view_epoch {
                        self.losses = losses;
                        self.recompute_health();
                    }
                }
                WorkerMsg::CheckpointInstalled(res) => {
                    self.installing_checkpoint = false;
                    self.checkpoint_note = Some(match res {
                        Ok(path) => Ok(format!(
                            "Saved as {} — in Generate's LoRA list.",
                            path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
                        )),
                        Err(e) => Err(e),
                    });
                }
                WorkerMsg::CaptionList(res) => {
                    self.caption_listing = false;
                    match res {
                        Ok(images) if images.is_empty() => {
                            self.caption_note = Some(Ok("Every image already has a sentence caption.".into()));
                        }
                        Ok(images) => {
                            let brief = std::mem::take(&mut self.caption_brief);
                            self.caption = Some(CaptionJob {
                                images,
                                next: 0,
                                current: None,
                                written: 0,
                                failed: 0,
                                failed_in_a_row: 0,
                                last_error: String::new(),
                                brief,
                            });
                        }
                        Err(e) => self.caption_note = Some(Err(e)),
                    }
                }
            }
        }
        self.drive_captions(ctx);
        if changed || self.running || self.setup_running || self.scanning_links || self.caption.is_some() {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
    }

    /// Tell the user something ended, wherever they are: the app's status
    /// line, and its taskbar button when another window is in front.
    fn announce(&mut self, ctx: &egui::Context, text: String) {
        self.notice = Some(text);
        ctx.send_viewport_cmd(egui::ViewportCommand::RequestUserAttention(egui::UserAttentionType::Informational));
    }

    fn push_log(&mut self, line: String) {
        self.logs.push(line);
        if self.logs.len() > 200 {
            let excess = self.logs.len() - 200;
            self.logs.drain(..excess);
        }
    }

    fn recompute_health(&mut self) {
        self.health = health::evaluate(
            self.step,
            self.total_steps,
            self.shown.as_ref().map_or(0, |run| run.job.step_offset),
            &self.losses,
            self.baseline_metrics[0].as_ref(),
            self.latest_metrics[0].as_ref(),
            self.latest_metrics[2].as_ref(),
        );
    }

    fn refresh_hw_if_needed(&mut self, base: BaseModel, ctx: &egui::Context) {
        if base != self.install_base {
            // Each model has its own files: never one's under the other's name.
            self.install_base = base;
            self.install = krea2::inspect_install_for(base);
        }
        if self.last_hw_check.is_none_or(|t| t.elapsed() > Duration::from_secs(10)) {
            // The first GPU reading is taken on a background thread. Until it
            // is in, this one is empty ("0 GB VRAM"): keep asking, a few times
            // a second, instead of showing that for the next 10 seconds (and
            // then until something else made the window redraw).
            let probed = gpu::local_gpu_probed();
            self.local_gpu = gpu::cached_local_gpu();
            if probed {
                self.install = krea2::inspect_install_for(base);
                self.last_hw_check = Some(Instant::now());
            } else {
                if !self.install_read {
                    self.install = krea2::inspect_install_for(base);
                    self.install_read = true;
                }
                ctx.request_repaint_after(Duration::from_millis(200));
            }
        }
    }

    fn trigger_link_scan(&mut self, port: u16, ctx: &egui::Context) {
        if self.scanning_links {
            return;
        }
        self.scanned_once = true;
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();
        // Only "scanning" if the thread really started, or the button would
        // say Scanning… forever.
        self.scanning_links = std::thread::Builder::new()
            .name("train-link-scan".into())
            .spawn(move || {
                let _ = gpu::detect_local_gpu_fresh();
                let hosts = crate::link::probe_training_hosts(port);
                let _ = tx.send(WorkerMsg::ScanDone(hosts));
                ctx_c.request_repaint();
            })
            .is_ok();
    }

    /// Keep [`Self::dataset_scan`] current for `source` without reading the
    /// disk on the UI thread: a reading is started when the folder changes,
    /// and again every 10 seconds while the tab is showing.
    fn refresh_dataset_scan(&mut self, source: &DatasetSource, ctx: &egui::Context) {
        if source.dir.as_os_str().is_empty() {
            self.dataset_source = DatasetSource::default();
            self.dataset_scan = None;
            self.dataset_warning = None;
            return;
        }
        let changed = &self.dataset_source != source;
        if changed {
            // Never the last folder's numbers under the new folder's name.
            self.dataset_source = source.clone();
            self.dataset_scan = None;
            self.dataset_warning = None;
        }
        let stale = self.dataset_scanned_at.is_none_or(|t| t.elapsed() > Duration::from_secs(10));
        if self.dataset_scanning || !(changed || (stale && !self.running)) {
            return;
        }
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();
        let source = source.clone();
        self.dataset_scanning = std::thread::Builder::new()
            .name("train-dataset-scan".into())
            .spawn(move || {
                let scan = dataset::scan_dataset(&source);
                let _ = tx.send(WorkerMsg::DatasetScanned { source, scan });
                ctx_c.request_repaint();
            })
            .is_ok();
        if !self.dataset_scanning {
            // Couldn't start one: wait for the next round, not the next frame.
            self.dataset_scanned_at = Some(Instant::now());
        }
    }

    /// What to say about the scanned folder for `trigger`. Worked out again
    /// only when the trigger word or the scan changes.
    fn dataset_warning(&mut self, trigger: &str) -> Option<String> {
        let scan = self.dataset_scan.as_ref()?;
        if self.dataset_warning.as_ref().is_none_or(|(for_trigger, _)| for_trigger != trigger) {
            self.dataset_warning = Some((trigger.to_string(), scan.warning(trigger)));
        }
        self.dataset_warning.as_ref().and_then(|(_, w)| w.clone())
    }

    fn resolve_target(&self, ts: &TrainSettings, link_use_training: bool) -> ResolvedTarget {
        let best_link = if link_use_training {
            crate::link::pick_best_training_host(&self.link_hosts)
        } else {
            None
        };
        // (Nothing trains on a computer that can't: whatever is set, it's a Link
        // PC — the one picked, or the best.)
        if !crate::link::runs_here() {
            let picked = self.link_hosts.iter().find(|h| {
                ts.compute_mode == ComputeMode::SpecificLink && h.key == ts.preferred_host_key && h.eligible()
            });
            return match picked.filter(|_| link_use_training).or(best_link) {
                Some(host) => ResolvedTarget::Remote(host.clone()),
                None if !link_use_training => {
                    ResolvedTarget::Unavailable("Turn on \"AI training\" in Settings → Link to train on a connected PC.".into())
                }
                None => ResolvedTarget::Unavailable(format!(
                    "Training runs on a PC with {MIN_KREA2_VRAM_LABEL} of VRAM or more. Pair one in Settings → Link and click Scan PCs."
                )),
            };
        }
        match ts.compute_mode {
            ComputeMode::Auto => {
                // (A GPU that shares the PC's memory is the slow way when a
                // graphics card can be had over Link.)
                let card_on_link = best_link.is_some_and(|host| host.has_card());
                if self.local_gpu.can_train_krea2() && !(self.local_gpu.shares_memory() && card_on_link) {
                    ResolvedTarget::Local(self.local_gpu.clone())
                } else if let Some(host) = best_link {
                    ResolvedTarget::Remote(host.clone())
                } else {
                    ResolvedTarget::Unavailable(format!(
                        "This PC has {:.0} GB VRAM (Krea 2 needs {MIN_KREA2_VRAM_LABEL} or more). Pair a higher-VRAM PC in Settings → Link and click Scan PCs.",
                        self.local_gpu.vram_total_gb
                    ))
                }
            }
            ComputeMode::MostVram => {
                let local_v = if self.local_gpu.can_train_krea2() { self.local_gpu.vram_total_gb } else { 0.0 };
                // A graphics card's before any that is shared with the PC.
                let card_here = !self.local_gpu.shares_memory();
                if let Some(host) = best_link
                    && if host.has_card() == card_here { host.vram_gb > local_v + 0.5 } else { host.has_card() }
                {
                    return ResolvedTarget::Remote(host.clone());
                }
                if self.local_gpu.can_train_krea2() {
                    ResolvedTarget::Local(self.local_gpu.clone())
                } else if let Some(host) = best_link {
                    ResolvedTarget::Remote(host.clone())
                } else {
                    ResolvedTarget::Unavailable(format!(
                        "No local or paired Link PC with {MIN_KREA2_VRAM_LABEL} of VRAM or more found yet. Click Scan PCs."
                    ))
                }
            }
            ComputeMode::LocalOnly => {
                if self.local_gpu.can_train_krea2() {
                    ResolvedTarget::Local(self.local_gpu.clone())
                } else {
                    ResolvedTarget::Unavailable(format!(
                        "This PC ({}) has less than {MIN_KREA2_VRAM_LABEL} of VRAM. Switch to Auto to train on a Link PC.",
                        self.local_gpu.label()
                    ))
                }
            }
            ComputeMode::SpecificLink => {
                if let Some(host) = self.link_hosts.iter().find(|h| h.key == ts.preferred_host_key && h.eligible()) {
                    ResolvedTarget::Remote(host.clone())
                } else if let Some(host) = best_link {
                    ResolvedTarget::Remote(host.clone())
                } else {
                    ResolvedTarget::Unavailable("No eligible paired Link PC online. Click Scan PCs.".into())
                }
            }
        }
    }

    fn start_local_setup(&mut self, plan: SetupPlan, ctx: &egui::Context) {
        if self.setup_running || self.running {
            return;
        }
        self.setup_running = true;
        self.setup_error = None;
        self.setup_stage = format!("Starting {} trainer setup…", plan.base.label());
        let cancel = Arc::new(AtomicBool::new(false));
        self.setup_cancel = cancel.clone();
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();

        let started = std::thread::Builder::new().name("krea2-train-setup".into()).spawn(move || {
            let res = krea2::run_setup(plan, &cancel, &mut |ev| {
                match ev {
                    EngineEvent::Stage(s) => {
                        let _ = tx.send(WorkerMsg::SetupStage(s));
                    }
                    EngineEvent::Log(l) => {
                        let _ = tx.send(WorkerMsg::SetupLog(l));
                    }
                    _ => {}
                }
                ctx_c.request_repaint();
            });
            let _ = tx.send(WorkerMsg::SetupDone(res));
            ctx_c.request_repaint();
        });
        if let Err(e) = started {
            // Nothing will ever report back: don't leave the tab "setting up".
            self.setup_running = false;
            self.setup_error = Some(format!("Couldn't start setup: {e}"));
        }
    }

    /// Forget the run on screen: its numbers, pictures and checkpoints.
    fn clear_view(&mut self) {
        self.view_epoch += 1;
        self.step = 0;
        self.total_steps = 0;
        self.secs_per_step = None;
        self.losses.clear();
        self.logs.clear();
        self.previews.clear();
        self.baseline_stamps = [None, None, None];
        self.baseline_metrics = [None, None, None];
        self.latest_metrics = [None, None, None];
        self.checkpoints.clear();
        self.checkpoint_pick = None;
        self.checkpoint_note = None;
        // The last run's pictures (and their textures) go with it.
        self.textures.clear();
        self.selected_step = None;
        self.last_outcome = None;
        self.shown = None;
        self.health = HealthReport::default();
    }

    /// Start a run: the job in the settings on the folder chosen there, or —
    /// with `carry` — the rest of the run on screen, from one of its checkpoints.
    fn start_training(&mut self, ts: &TrainSettings, target: ResolvedTarget, carry: Option<CarryOn>, ctx: &egui::Context) {
        if self.running || self.setup_running {
            return;
        }
        let continuing = carry.is_some();
        let (job, source) = match carry {
            Some(c) => (
                c.job,
                RunSource { dataset: c.dataset, init_weights: Some(c.from.path), continued_from: c.continued_from },
            ),
            None => (ts.job.clone(), RunSource { dataset: ts.source(), ..Default::default() }),
        };
        if !source.dataset.dir.is_dir() {
            self.error = Some(if continuing {
                format!("The folder that run trained on isn't there any more ({}).", source.dataset.dir.display())
            } else {
                "Choose a training image folder first.".into()
            });
            return;
        }
        let job = job.sanitized();
        if continuing {
            // The run being carried on stays on screen — its Step 0 pictures,
            // its loss curve, its checkpoints — and this one adds to it.
            self.view_epoch += 1;
            self.last_outcome = None;
            self.checkpoint_note = None;
            self.logs.clear();
            self.secs_per_step = None;
        } else {
            self.clear_view();
        }
        self.running = true;
        self.error = None;
        self.step = job.step_offset;
        self.total_steps = job.end_step();
        self.health = HealthReport {
            grade: HealthGrade::WarmingUp,
            summary: "Preparing dataset and caching latents…".into(),
            advice: if continuing {
                format!("Carrying on from step {} — new previews are added to the ones above.", job.step_offset)
            } else {
                "Live previews appear automatically starting at Step 0 (baseline).".into()
            },
            ..Default::default()
        };

        let cancel = Arc::new(AtomicBool::new(false));
        self.run_cancel = cancel.clone();
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();
        let epoch = self.view_epoch;
        let remote = matches!(target, ResolvedTarget::Remote(_));
        self.shown = Some(ShownRun { job: job.clone(), dataset: source.dataset.clone(), remote });
        let what = job.base.label();

        let started = match target {
            ResolvedTarget::Local(gpu_info) => {
                self.running_on = format!("This PC ({})", gpu_info.label());
                self.stage = format!("Starting local {what} training…");
                std::thread::Builder::new().name("krea2-train-local".into()).spawn(move || {
                    let mut base_stamps: [Option<BaselineStamp>; 3] = [None, None, None];
                    let res = krea2::run_training(&source, &job, &gpu_info, RunFor::ThisPc, &cancel, &mut |ev| {
                        forward_engine_event(ev, epoch, &mut base_stamps, &tx, &ctx_c);
                    })
                    .map(|r| RunOutcome {
                        final_lora: r.final_lora,
                        final_step: r.final_step,
                        installed_to_comfy: r.installed_to_comfy,
                        output_dir: Some(r.output_dir),
                        ran_on: format!("This PC ({})", gpu_info.label()),
                    });
                    let _ = tx.send(WorkerMsg::RunDone(res));
                    ctx_c.request_repaint();
                })
            }
            ResolvedTarget::Remote(host) => {
                self.running_on = format!("{} via Link ({})", host.name, host.gpu_label());
                self.stage = format!("Connecting to {} ({:.0} GB VRAM)…", host.name, host.vram_gb);
                std::thread::Builder::new().name("krea2-train-remote".into()).spawn(move || {
                    let res = run_remote_training(&source, &job, &host, epoch, &cancel, &tx, &ctx_c);
                    let _ = tx.send(WorkerMsg::RunDone(res));
                    ctx_c.request_repaint();
                })
            }
            ResolvedTarget::Unavailable(why) => {
                self.running = false;
                self.error = Some(why);
                return;
            }
        };
        if let Err(e) = started {
            // Nothing will ever report back: don't leave the tab "training".
            self.running = false;
            self.stage.clear();
            self.error = Some(format!("Couldn't start training: {e}"));
        }
    }

    /// Read the runs kept on disk again (on a background thread), tidying
    /// first what runs that never got to finish left behind when `tidy`.
    fn list_runs(&mut self, ctx: &egui::Context, tidy: bool) {
        // (A test's TrainState never looks at this PC's own runs.)
        if self.runs_listing || cfg!(test) {
            return;
        }
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();
        self.runs_listing = std::thread::Builder::new()
            .name("train-list-runs".into())
            .spawn(move || {
                if tidy {
                    runs::tidy_orphans();
                }
                let _ = tx.send(WorkerMsg::RunsListed(runs::list_runs()));
                ctx_c.request_repaint();
            })
            .is_ok();
    }

    /// Put a past run on screen: its previews, loss curve and checkpoints.
    fn open_run(&mut self, run: &RunInfo, ctx: &egui::Context) {
        if self.running {
            return;
        }
        self.clear_view();
        self.error = None;
        let epoch = self.view_epoch;
        self.step = run.last_step;
        self.total_steps = run.total_steps.max(run.last_step);
        self.stage = match (&run.manifest, run.status) {
            (Some(m), RunStatus::Failed) if !m.error.is_empty() => format!("{} · {} — {}", run.name, run.when, m.error),
            _ => format!("{} · {} — {}", run.name, run.when, run.status.label()),
        };
        self.running_on = run.manifest.as_ref().map(|m| m.ran_on.clone()).unwrap_or_default();
        self.checkpoints = run.checkpoints.clone();
        self.shown = run.manifest.as_ref().map(|m| ShownRun {
            job: m.job.clone(),
            dataset: DatasetSource { dir: PathBuf::from(&m.dataset_folder), include_subfolders: m.include_subfolders },
            remote: run.remote,
        });
        // A run from before runs kept their settings: its checkpoints can
        // still be saved as LoRAs, under the run's name.
        if self.shown.is_none() {
            self.shown = Some(ShownRun {
                job: Krea2JobConfig { lora_name: run.name.clone(), steps: 0, ..Default::default() },
                dataset: DatasetSource::default(),
                remote: run.remote,
            });
        }
        let dir = run.dir.clone();
        let offset = run.step_offset();
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();
        let _ = std::thread::Builder::new().name("train-open-run".into()).spawn(move || {
            let _ = tx.send(WorkerMsg::RunLoaded { epoch, losses: runs::read_losses(&dir, 600) });
            ctx_c.request_repaint();
            let mut base_stamps: [Option<BaselineStamp>; 3] = [None, None, None];
            for (step, role, path) in runs::run_previews(&dir, offset) {
                send_preview(step, role, path, epoch, &mut base_stamps, &tx);
                ctx_c.request_repaint();
            }
        });
    }

    /// Delete a past run's folder (its checkpoints and previews; never a
    /// LoRA already saved into ComfyUI's LoRAs).
    fn delete_run(&mut self, run: &RunInfo, ctx: &egui::Context) {
        // The run on screen is that one: its pictures go with it.
        let on_screen = self.checkpoints.iter().map(|c| &c.path).chain(self.previews.iter().map(|p| &p.path));
        let showing = on_screen.into_iter().any(|p| p.starts_with(&run.dir));
        if showing && !self.running {
            self.clear_view();
            self.stage.clear();
        }
        // (A handful of files, removed here: the list is right the next frame.)
        match runs::delete_run(&run.dir) {
            Ok(()) => {
                self.history_note = None;
                self.runs.retain(|r| r.dir != run.dir);
            }
            Err(e) => self.history_note = Some(e),
        }
        self.list_runs(ctx, false);
    }

    /// The checkpoint picked in the list, or — with none picked — the latest.
    fn picked_checkpoint(&self) -> Option<&Checkpoint> {
        self.checkpoint_pick
            .as_ref()
            .and_then(|picked| self.checkpoints.iter().find(|c| &c.path == picked))
            .or_else(|| self.checkpoints.last())
    }

    /// Save the picked checkpoint into ComfyUI's LoRAs under a name of its own.
    fn install_picked_checkpoint(&mut self, ctx: &egui::Context) {
        let (Some(saved), Some(shown)) = (self.picked_checkpoint().cloned(), self.shown.clone()) else {
            return;
        };
        if self.installing_checkpoint {
            return;
        }
        self.checkpoint_note = None;
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();
        self.installing_checkpoint = std::thread::Builder::new()
            .name("train-install-checkpoint".into())
            .spawn(move || {
                // What a Link host sends as the finished LoRA is already in
                // the form ComfyUI loads; everything else is as the trainer
                // saved it.
                let res = if saved.is_final && shown.remote {
                    krea2::install_lora_to_comfy(&saved.path, &shown.job)
                } else {
                    krea2::install_checkpoint(&saved.path, &shown.job, saved.step)
                };
                let _ = tx.send(WorkerMsg::CheckpointInstalled(res));
                ctx_c.request_repaint();
            })
            .is_ok();
    }

    /// The run that would carry the one on screen on from the picked
    /// checkpoint, when there is anything left of it to train.
    fn carry_on_plan(&self) -> Option<CarryOn> {
        let shown = self.shown.as_ref()?;
        let picked = self.picked_checkpoint()?;
        // The trainer's own file for that step (what a Link host sends as the
        // finished Z-Image LoRA is converted for ComfyUI, and can't be loaded
        // back into the trainer).
        let from = self
            .checkpoints
            .iter()
            .find(|c| c.step == picked.step && !c.is_final)
            .or((!(picked.is_final && shown.remote && shown.job.base == BaseModel::ZImage)).then_some(picked))?;
        // (A run from before runs kept their settings can't be carried on.)
        if shown.dataset.dir.as_os_str().is_empty() || shown.job.steps == 0 {
            return None;
        }
        // The rest of the run — or, when it had got to its end, some more.
        let (job, extends) = match shown.job.continued(from.step) {
            Some(job) => (job, false),
            None if from.step >= shown.job.end_step().saturating_sub(krea2::MIN_STEPS) => {
                (shown.job.extended(from.step, EXTRA_STEPS), true)
            }
            None => return None,
        };
        let continued_from = run_folder_of(&from.path)
            .and_then(|dir| dir.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_default();
        Some(CarryOn { job, from: from.clone(), dataset: shown.dataset.clone(), continued_from, extends })
    }

    /// Have the chat model describe the images of `source` that have no
    /// sentence caption yet (all of them with `redo_all`), each into a
    /// `.caption` file beside its image. The `.txt` tag files are never touched.
    fn start_captions(&mut self, source: &DatasetSource, job: &Krea2JobConfig, redo_all: bool, ctx: &egui::Context) {
        if self.caption.is_some() || self.caption_listing || self.running {
            return;
        }
        self.caption_note = None;
        self.caption_brief = caption_brief(job);
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();
        let source = source.clone();
        self.caption_listing = std::thread::Builder::new()
            .name("train-caption-list".into())
            .spawn(move || {
                let _ = tx.send(WorkerMsg::CaptionList(dataset::images_to_caption(&source, redo_all)));
                ctx_c.request_repaint();
            })
            .is_ok();
    }

    /// Stop writing captions; the ones already written stay.
    fn stop_captions(&mut self) {
        if let Some(job) = self.caption.take() {
            self.caption_note = Some(Ok(caption_summary(&job, true)));
            self.dataset_scanned_at = None;
        }
    }

    /// Move the caption job on: take in the model's answer for the image it
    /// is on, write it down, ask about the next.
    fn drive_captions(&mut self, ctx: &egui::Context) {
        let Some(job) = self.caption.as_mut() else {
            return;
        };
        if let Some((image, ask)) = job.current.as_mut() {
            let Some(answer) = ask.poll() else {
                return;
            };
            let image = image.clone();
            job.current = None;
            let written = answer.and_then(|text| {
                let text = tidy_caption(&text);
                if text.is_empty() {
                    return Err("The chat model wrote nothing.".to_string());
                }
                std::fs::write(image.with_extension(dataset::CAPTION_EXT), text).map_err(|e| format!("Couldn't save the caption: {e}"))
            });
            match written {
                Ok(()) => {
                    job.written += 1;
                    job.failed_in_a_row = 0;
                }
                Err(why) => {
                    job.failed += 1;
                    job.failed_in_a_row += 1;
                    job.last_error = why;
                }
            }
        }
        // A model that can't answer isn't asked about every image in turn.
        if job.failed_in_a_row >= 3 || job.next >= job.images.len() {
            let done = self.caption.take().expect("checked above");
            self.caption_note = Some(if done.failed_in_a_row >= 3 {
                Err(format!("Stopped after {} captions: {}", done.written, done.last_error))
            } else {
                Ok(caption_summary(&done, false))
            });
            // Read the folder again: the captions count has changed.
            self.dataset_scanned_at = None;
            return;
        }
        let image = job.images[job.next].clone();
        job.next += 1;
        // One to three sentences, answered straight away (a thought first is
        // most of the wait, forty times over).
        let params = crate::llm::GenParams {
            temperature: 0.4,
            max_tokens: 260,
            thinking: crate::llm::ThinkLevel::Off,
            ..Default::default()
        };
        // The tags it already has say what the model can't see (a name, a
        // series), so they go along.
        let mut ask = "Write the caption for this image.".to_string();
        if let Some((tags, false)) = dataset::read_caption(&image) {
            let tags: String = tags.chars().take(600).collect();
            ask.push_str(&format!(" Its tags, for reference (don't list them): {tags}"));
        }
        // The chat model is about to load, and on a graphics card the two
        // share, an idle image model has it: that steps aside first.
        crate::llm::image_model_steps_aside(!crate::llm::worker_loaded() && crate::generate::amd_takes_turns());
        match crate::llm::ask_once_about(ctx, job.brief.clone(), CAPTION_ACK, ask, Some(image.clone()), params) {
            Ok(asked) => job.current = Some((image, asked)),
            Err(why) => {
                crate::llm::image_model_steps_aside(false);
                // Nothing to ask: no model, or one that reads text only.
                let written = job.written;
                self.caption = None;
                self.caption_note = Some(Err(if written > 0 { format!("Stopped after {written} captions: {why}") } else { why }));
                self.dataset_scanned_at = None;
            }
        }
    }

    /// The texture for a preview picture, once it is ready. The file is read
    /// and decoded on a background thread (never on the UI thread, where a
    /// 1024px PNG is a visible hitch), once: one that can't be read is not
    /// tried again every frame.
    fn preview_texture(&mut self, ctx: &egui::Context, path: &Path) -> Option<egui::TextureId> {
        match self.textures.get(path) {
            Some(PreviewTex::Ready(h)) => return Some(h.id()),
            Some(PreviewTex::Loading | PreviewTex::Failed) => return None,
            None => {}
        }
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();
        let file = path.to_path_buf();
        let started = std::thread::Builder::new().name("train-preview-decode".into()).spawn(move || {
            let image = decode_preview(&file);
            let _ = tx.send(WorkerMsg::PreviewDecoded { path: file, image });
            ctx_c.request_repaint();
        });
        let state = if started.is_ok() { PreviewTex::Loading } else { PreviewTex::Failed };
        self.textures.insert(path.to_path_buf(), state);
        None
    }
}

/// The run folder (`training/runs/<name>_<stamp>`, or the same under
/// `remote_runs`) a checkpoint or preview is in.
fn run_folder_of(file: &Path) -> Option<PathBuf> {
    let root = krea2::training_root();
    let parents = [root.join("runs"), root.join("remote_runs")];
    file.ancestors().find(|a| parents.iter().any(|p| a.parent() == Some(p.as_path()))).map(Path::to_path_buf)
}

/// What the chat model answers the caption brief with.
const CAPTION_ACK: &str = "Understood. Send me an image and I'll answer with its caption and nothing else.";

/// What the chat model is told before it is shown the images of a dataset.
fn caption_brief(job: &Krea2JobConfig) -> String {
    let trigger = job.trigger_word.trim();
    let mut brief = String::from(
        "You write captions for images that will train an image-generation LoRA. For each image I send, answer with \
         one caption and nothing else: one to three plain English sentences saying what is in the picture — the \
         subject, what they wear and do, the setting, the light, the framing, and what kind of picture it is \
         (photo, illustration, render). Describe only what can be seen. No lists, no tags, no quotation marks, no \
         preamble, no remarks about the task.",
    );
    match job.preset {
        TrainPreset::Style => brief.push_str(
            " The LoRA learns an art style, so describe what is shown and leave the style itself (the medium, the \
             brushwork, the look) out of the caption.",
        ),
        _ if !trigger.is_empty() => brief.push_str(&format!(
            " The LoRA learns one subject, called \"{trigger}\". Call the main subject \"{trigger}\" — as in \
             \"{trigger} sitting on a bench\" — and don't describe the features that are the same in every picture \
             of it (its face, its build); describe what changes: clothes, pose, expression, place, light."
        )),
        _ => {}
    }
    brief
}

/// A caption as it is saved: one line, without the wrapping a model adds.
fn tidy_caption(text: &str) -> String {
    let wrapping = |c: char| c == '"' || c == '“' || c == '”' || c == '*' || c.is_whitespace();
    let one_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut text = one_line.trim_matches(wrapping);
    for lead in ["Caption:", "caption:"] {
        if let Some(rest) = text.strip_prefix(lead) {
            text = rest.trim_matches(wrapping);
        }
    }
    text.chars().take(1200).collect()
}

/// How a round of caption writing went, in a line.
fn caption_summary(job: &CaptionJob, stopped: bool) -> String {
    let mut line = format!(
        "{} {} caption{}",
        if stopped { "Stopped —" } else { "Done —" },
        job.written,
        if job.written == 1 { "" } else { "s" }
    );
    line.push_str(" written (.caption files beside the images; your .txt tags are untouched)");
    if job.failed > 0 {
        line.push_str(&format!(", {} couldn't be ({})", job.failed, job.last_error));
    }
    line.push('.');
    line
}

/// Read a preview picture and scale it for the tab (640px at most).
fn decode_preview(path: &Path) -> Option<egui::ColorImage> {
    let rgba = image::open(path).ok()?.thumbnail(640, 640).to_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    Some(egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw()))
}

/// Room a row keeps on its right for a status pill ("12 GB VRAM", "Ready"):
/// less than a row's usual control, so the text beside it gets the width.
const PILL_W: f32 = 108.0;

/// How wide each of `n` choices of a segmented control can be for the whole
/// control to fit the card: an equal share of what the card has left, never
/// more than `most`. A control wider than its card stretched the card past
/// the window's edge, which cut off its right border and everything
/// right-aligned in it.
fn segment_width(ui: &egui::Ui, n: usize, most: f32) -> f32 {
    // (The control adds 3 points of padding at each end.)
    ((ui.available_width() - 6.0) / n.max(1) as f32).floor().clamp(36.0, most)
}

/// A prompt's role in a word, for under a small picture.
fn role_word(role: PromptRole) -> &'static str {
    match role {
        PromptRole::Subject => "Subject",
        PromptRole::NewScene => "New scene",
        PromptRole::Control => "Control",
    }
}

/// One choice among a few (a step, a prompt): a small pill, filled in the
/// accent when it is the chosen one. The same size either way, so choosing
/// one never moves the others — the app's action pill is wider and taller
/// when filled, which made the row jump on every click.
fn chip(ui: &mut egui::Ui, label: &str, chosen: bool) -> egui::Response {
    let galley = ui.painter().layout_no_wrap(label.to_string(), crate::settings::bold(12.0), egui::Color32::PLACEHOLDER);
    let size = egui::vec2(galley.size().x + 28.0, 30.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::RadioButton, true, chosen, label));
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let hot = resp.hovered() || resp.has_focus();
        let round = rect.height() / 2.0;
        let p = ui.painter();
        if chosen {
            p.rect_filled(rect, round, crate::theme::selection_outline());
        } else {
            if hot {
                p.rect_filled(rect, round, TEXT().gamma_multiply(0.06));
            }
            p.rect_stroke(rect, round, egui::Stroke::new(1.0_f32, EDGE()), egui::StrokeKind::Inside);
        }
        let ink = if chosen {
            egui::Color32::WHITE
        } else if hot {
            TEXT()
        } else {
            MUTED()
        };
        p.galley(rect.center() - galley.size() / 2.0, galley, ink);
    }
    resp
}

/// The steps that have previews, as chips that wrap onto as many lines as
/// they need: "Step 0", then just the numbers (a long run has a dozen, and
/// "Step" on every one took three lines of the card). The step clicked, if any.
fn step_chips(ui: &mut egui::Ui, steps: &[u32], active: u32) -> Option<u32> {
    let mut picked = None;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
        for &s in steps {
            let label = if s == 0 { "Step 0".to_string() } else { s.to_string() };
            if chip(ui, &label, s == active).on_hover_text(format!("Step {s}")).clicked() {
                picked = Some(s);
            }
        }
    });
    picked
}

/// One line of muted text that never makes its row wider: cut short with an
/// ellipsis when it doesn't fit (the whole of it shows on hover).
fn one_line(ui: &mut egui::Ui, text: &str, color: egui::Color32, size: f32) {
    ui.add(egui::Label::new(egui::RichText::new(text).color(color).size(size)).truncate());
}

/// Where a preview goes while its picture is still loading: the same square,
/// so the row doesn't jump when it arrives.
fn preview_placeholder(ui: &mut egui::Ui, side: f32, radius: u8) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::hover());
    ui.painter().rect_filled(rect, egui::CornerRadius::same(radius), PANEL());
}

fn role_index(r: PromptRole) -> usize {
    match r {
        PromptRole::Subject => 0,
        PromptRole::NewScene => 1,
        PromptRole::Control => 2,
    }
}

/// Look at a preview picture — how far it has moved from its Step 0 — and
/// pass it on to the tab.
fn send_preview(
    step: u32,
    role: PromptRole,
    path: PathBuf,
    epoch: u64,
    base_stamps: &mut [Option<BaselineStamp>; 3],
    tx: &mpsc::Sender<WorkerMsg>,
) {
    if let Ok(img) = image::open(&path) {
        let idx = role_index(role);
        let base = if step == 0 { None } else { base_stamps[idx].as_ref() };
        let (metrics, stamp) = health::analyze_preview(&img, base);
        if step == 0 {
            base_stamps[idx] = Some(stamp.clone());
        }
        let _ = tx.send(WorkerMsg::RunPreview { epoch, step, role, path, metrics, stamp });
    }
}

fn forward_engine_event(
    ev: EngineEvent,
    epoch: u64,
    base_stamps: &mut [Option<BaselineStamp>; 3],
    tx: &mpsc::Sender<WorkerMsg>,
    ctx: &egui::Context,
) {
    match ev {
        EngineEvent::Stage(s) => {
            let _ = tx.send(WorkerMsg::RunStage(s));
        }
        EngineEvent::Log(l) => {
            let _ = tx.send(WorkerMsg::RunLog(l));
        }
        EngineEvent::Progress { step, total_steps, loss, secs_per_step } => {
            let _ = tx.send(WorkerMsg::RunProgress { step, total_steps, loss, secs_per_step });
        }
        EngineEvent::Preview { step, role, path } => send_preview(step, role, path, epoch, base_stamps, tx),
        EngineEvent::Checkpoint { step, path } => {
            let _ = tx.send(WorkerMsg::RunCheckpoint(Checkpoint { step, path, is_final: false }));
        }
    }
    ctx.request_repaint();
}

// ---------------------------------------------------------------------------
// Link remote training: client dispatcher & host RPC handler (`train.run`)
// ---------------------------------------------------------------------------

/// What a host that streams checkpoints back and trains more than Krea 2
/// says first (`{"kind":"hello","protocol":2}`). A host from before that
/// says nothing of the kind — and would train Krea 2 whatever it was asked.
const LINK_TRAIN_PROTOCOL: u64 = 2;

/// Give a file a Link host sent its place in the run's folder.
fn keep_blob(arrived: &Path, dst: &Path) -> Option<PathBuf> {
    let _ = std::fs::remove_file(dst);
    match std::fs::rename(arrived, dst) {
        Ok(()) => Some(dst.to_path_buf()),
        Err(_) => {
            let _ = std::fs::remove_file(arrived);
            None
        }
    }
}

/// If this run carried on from a stopped run's partial LoRA, replace that file
/// with `dst` so a half-trained LoRA isn't left beside the new one.
fn replace_partial_lora_if_any(dst: PathBuf, partial: &Option<PathBuf>, tx: &mpsc::Sender<WorkerMsg>) -> PathBuf {
    if let Some(old) = partial
        && krea2::replace_partial_lora(&dst, old)
    {
        let _ = tx.send(WorkerMsg::RunLog(format!(
            "Replaced the stopped run's LoRA: {}",
            old.file_name().unwrap_or_default().to_string_lossy()
        )));
        old.clone()
    } else {
        dst
    }
}

/// Train on a Link host: the images are packed and sent, and what comes back
/// — progress, previews, every checkpoint, the finished LoRA — is kept in a
/// run folder of this PC's own (`training/remote_runs/`), like a local run's.
/// If the connection is lost, the checkpoints that had arrived stay, and the
/// run can be carried on from the latest of them.
fn run_remote_training(
    source: &RunSource,
    job: &Krea2JobConfig,
    host: &crate::link::TrainingHost,
    epoch: u64,
    cancel: &Arc<AtomicBool>,
    tx: &mpsc::Sender<WorkerMsg>,
    ctx: &egui::Context,
) -> Result<RunOutcome, String> {
    let stage = |s: String| {
        let _ = tx.send(WorkerMsg::RunStage(s));
        ctx.request_repaint();
    };
    let log_line = |l: String| {
        let _ = tx.send(WorkerMsg::RunLog(l));
        ctx.request_repaint();
    };
    // (This PC only waits, but asleep it would drop the connection.)
    let _awake = runs::KeepAwake::new();
    stage(format!("Packing dataset for {}…", host.name));
    let work = crate::link::job_dir("train-send");
    // The packed copy of the images goes when this function returns, however it returns.
    let work_c = work.clone();
    let _remove_work = OnDrop(move || {
        let _ = std::fs::remove_dir_all(&work_c);
    });
    let zip_path = work.join("dataset.zip");
    let count = dataset::pack_zip(&source.dataset, &zip_path, krea2::DATASET_MAX_FILES, krea2::DATASET_MAX_BYTES)?;
    log_line(format!("Uploading {count} images to {} ({}) over encrypted Link…", host.name, host.gpu_label()));

    let (peer, owned_peer) = crate::link::connect_training_peer(host)?;
    // A session opened just for this job is closed on every way out too.
    let peer_c = peer.clone();
    let _close_peer = OnDrop(move || {
        if owned_peer {
            peer_c.close();
        }
    });
    let body = json!({
        "model": match job.base {
            BaseModel::Krea2 => "krea2",
            BaseModel::ZImage => "zimage",
        },
        "job": job,
        // Every checkpoint as it is saved, not just the LoRA at the end.
        "want_checkpoints": true,
    });
    let mut files = vec![crate::link::BlobSrc::File { name: "dataset.zip".into(), path: zip_path.clone() }];
    if let Some(init) = &source.init_weights {
        files.push(crate::link::BlobSrc::File { name: "init.safetensors".into(), path: init.clone() });
    }
    // What comes back is kept like a local run's output: the newest few
    // (never the run this one carries on).
    let received = krea2::training_root().join("remote_runs");
    let protect = source.init_weights.as_deref().and_then(run_folder_of);
    let partial = protect.as_deref().and_then(|dir| krea2::partial_lora_of(dir, &krea2::comfy_loras_dir()));
    krea2::prune_runs(&received, krea2::KEEP_RUNS.saturating_sub(1), protect.as_deref(), &mut |ev| {
        if let EngineEvent::Log(l) = ev {
            let _ = tx.send(WorkerMsg::RunLog(l));
        }
    });
    let stamp = chrono::Local::now();
    let clean_name = job.clean_name();
    let recv_dir = received.join(format!("{clean_name}_{}", stamp.format("%Y%m%d_%H%M%S")));
    std::fs::create_dir_all(&recv_dir).map_err(|e| format!("create local output dir: {e}"))?;
    let ran_on = format!("{} via Link ({})", host.name, host.gpu_label());
    let mut log = runs::RunLog::start(
        &recv_dir,
        runs::RunManifest {
            job: job.clone(),
            dataset_folder: source.dataset.dir.to_string_lossy().into_owned(),
            include_subfolders: source.dataset.include_subfolders,
            started: stamp.format("%Y-%m-%d %H:%M").to_string(),
            ran_on: ran_on.clone(),
            remote: true,
            continued_from: source.continued_from.clone(),
            ..Default::default()
        },
    );

    stage(format!("Uploading dataset to {}…", host.name));
    let mut call = match peer.call("train.run", body, files, &recv_dir) {
        Ok(call) => call,
        Err(e) => {
            log.release();
            let _ = std::fs::remove_dir_all(&recv_dir);
            // (A host from before runs could be carried on takes one file only.)
            return Err(if source.init_weights.is_some() && e.contains("not several files") {
                format!("{} runs an older Clarity TagFlow that can't carry a run on — update it there.", host.name)
            } else {
                e
            });
        }
    };

    let mut base_stamps: [Option<BaselineStamp>; 3] = [None, None, None];
    let mut final_lora: Option<PathBuf> = None;
    let mut installed: Option<PathBuf> = None;
    let mut final_step = job.end_step();
    let mut kept_anything = false;
    let mut next_is_final = false;
    // A host that doesn't say hello is one from before Z-Image: it would
    // train Krea 2 on these images whatever the job says.
    let needs_new_host = job.base != BaseModel::Krea2;
    let mut greeted = false;
    let too_old = std::cell::Cell::new(false);

    let res = crate::link::finish_call(&mut call, &|| cancel.load(Ordering::SeqCst) || too_old.get(), &mut |ev| match ev {
        crate::link::CallEvent::Event(v) => {
            let Some(kind) = v.get("kind").and_then(Value::as_str) else {
                return;
            };
            if kind == "hello" {
                greeted = v.get("protocol").and_then(Value::as_u64).is_some_and(|p| p >= LINK_TRAIN_PROTOCOL);
            } else if needs_new_host && !greeted {
                too_old.set(true);
                return;
            }
            match kind {
                "stage" => {
                    if let Some(s) = v.get("text").and_then(Value::as_str) {
                        let _ = tx.send(WorkerMsg::RunStage(format!("[{}] {s}", host.name)));
                    }
                }
                "log" => {
                    if let Some(l) = v.get("text").and_then(Value::as_str) {
                        let _ = tx.send(WorkerMsg::RunLog(l.to_string()));
                    }
                }
                "progress" => {
                    let step = v.get("step").and_then(Value::as_u64).unwrap_or(0) as u32;
                    let total = v.get("total").and_then(Value::as_u64).unwrap_or(job.end_step() as u64) as u32;
                    let loss = v.get("loss").and_then(Value::as_f64).map(|x| x as f32);
                    let spd = v.get("secs_per_step").and_then(Value::as_f64).map(|x| x as f32);
                    log.progress(step, loss);
                    let _ = tx.send(WorkerMsg::RunProgress { step, total_steps: total, loss, secs_per_step: spd });
                }
                // The step the LoRA that follows was saved at.
                "final" => {
                    next_is_final = true;
                    if let Some(step) = v.get("step").and_then(Value::as_u64) {
                        final_step = step as u32;
                    }
                }
                _ => {}
            }
            ctx.request_repaint();
        }
        crate::link::CallEvent::Blob { name, path } => {
            // Each file under a name of this PC's choosing, whatever the
            // host called it.
            let is_final_blob = next_is_final && name.ends_with(".safetensors");
            if is_final_blob {
                next_is_final = false;
            }
            if !is_final_blob && let Some((step, role)) = runs::remote_preview(&name) {
                let dst = recv_dir.join(format!("preview_{step:06}_{}.png", role_index(role)));
                if let Some(kept) = keep_blob(&path, &dst) {
                    kept_anything = true;
                    send_preview(step, role, kept, epoch, &mut base_stamps, tx);
                }
            } else if !is_final_blob && let Some(step) = runs::remote_checkpoint_step(&name) {
                let dst = recv_dir.join(format!("ckpt_{step:06}.safetensors"));
                if let Some(kept) = keep_blob(&path, &dst) {
                    kept_anything = true;
                    let _ = tx.send(WorkerMsg::RunCheckpoint(Checkpoint { step, path: kept, is_final: false }));
                }
            } else if name.ends_with(".safetensors") {
                let dst = recv_dir.join(format!("{clean_name}.safetensors"));
                if let Some(kept) = keep_blob(&path, &dst) {
                    kept_anything = true;
                    if let Ok(dst) = krea2::install_lora_to_comfy(&kept, job) {
                        installed = Some(replace_partial_lora_if_any(dst, &partial, tx));
                    }
                    final_lora = Some(kept.clone());
                    let _ = tx.send(WorkerMsg::RunCheckpoint(Checkpoint { step: final_step, path: kept, is_final: true }));
                }
            } else {
                let _ = std::fs::remove_file(&path);
            }
            ctx.request_repaint();
        }
        _ => {}
    });
    drop(call);

    let stopped = cancel.load(Ordering::SeqCst);
    if final_lora.is_some() {
        log.manifest.last_step = log.manifest.last_step.max(final_step);
    }
    let res = if too_old.get() {
        Err(format!(
            "{} runs an older Clarity TagFlow that can't train {} LoRAs — update it there, or train Krea 2.",
            host.name,
            job.base.label()
        ))
    } else {
        res
    };
    match res {
        Ok(_) => {
            log.finish(if stopped { RunStatus::Stopped } else { RunStatus::Finished }, "", installed.as_deref());
            Ok(RunOutcome { final_lora, final_step, installed_to_comfy: installed, output_dir: Some(recv_dir), ran_on })
        }
        Err(e) => {
            if !kept_anything {
                // Nothing came back: no folder for the list of runs either.
                log.release();
                let _ = std::fs::remove_dir_all(&recv_dir);
                return Err(e);
            }
            let saved = runs::run_checkpoints(&recv_dir, &clean_name, 0, 0).iter().any(|c| !c.is_final);
            if stopped {
                if final_lora.is_none()
                    && let Some(latest) = runs::run_checkpoints(&recv_dir, &clean_name, 0, 0)
                        .into_iter()
                        .filter(|c| !c.is_final)
                        .max_by_key(|c| c.step)
                {
                    let install_res = match job.base {
                        BaseModel::Krea2 => krea2::install_lora_to_comfy(&latest.path, job),
                        BaseModel::ZImage => krea2::install_checkpoint(&latest.path, job, latest.step),
                    };
                    match install_res {
                        Ok(dst) => installed = Some(replace_partial_lora_if_any(dst, &partial, tx)),
                        Err(why) => {
                            let _ = tx.send(WorkerMsg::RunLog(format!(
                                "Couldn't copy the latest checkpoint into ComfyUI's LoRAs folder: {why}"
                            )));
                        }
                    }
                    final_lora = Some(latest.path);
                    final_step = latest.step;
                    log.manifest.last_step = log.manifest.last_step.max(final_step);
                }
                if final_lora.is_some() {
                    log.finish(RunStatus::Stopped, "", installed.as_deref());
                    return Ok(RunOutcome { final_lora, final_step, installed_to_comfy: installed, output_dir: Some(recv_dir), ran_on });
                }
                log.finish(RunStatus::Stopped, "", installed.as_deref());
                return Err(e);
            }
            log.finish(RunStatus::Failed, &e, installed.as_deref());
            Err(if saved {
                format!("{e} The checkpoints that had arrived are kept: pick one under Checkpoints to save it as a LoRA, or carry on from it.")
            } else {
                e
            })
        }
    }
}

/// Serve an incoming `"train.run"` Link RPC on this host PC: unpack the dataset
/// zip, train on this PC's GPU, stream progress events, live preview PNGs and
/// (when asked) each checkpoint back to the requesting PC, and transfer the
/// finished `.safetensors`.
///
/// The job comes from another device, so nothing in it is taken as given: its
/// settings are brought into range ([`Krea2JobConfig::sanitized`]), the
/// archive is unpacked within limits, a checkpoint to carry on from is checked
/// to be a plain LoRA file before the trainer sees it, and when the call is
/// over — finished, failed or cancelled — none of the other person's images,
/// captions or LoRA remain on this PC, and nothing was added to this PC's own
/// LoRA list.
pub(crate) fn serve_remote(call: &crate::link::Incoming, ctx: &egui::Context) -> Result<Value, String> {
    if krea2::training_in_progress() {
        return Err("This host is already training a LoRA. Try again when it finishes.".into());
    }
    let job: Krea2JobConfig = call
        .body
        .get("job")
        .cloned()
        .ok_or_else(|| "Missing training job configuration".to_string())
        .and_then(|v| serde_json::from_value::<Krea2JobConfig>(v).map_err(|e| format!("Invalid training config: {e}")))?
        .sanitized();
    let what = job.base.label();

    let gpu = gpu::detect_local_gpu();
    if !gpu.can_train_krea2() {
        return Err(format!(
            "This host ({}) doesn't have enough VRAM for {what} training (needs {MIN_KREA2_VRAM_LABEL} or more).",
            gpu.label()
        ));
    }
    let install = krea2::inspect_install_for(job.base);
    if !install.ready() {
        return Err(format!(
            "The {what} trainer isn't set up on this host yet (open Settings → AI Training on that PC, choose {what} and click Set up). Missing: {}.",
            install.missing_summary().join(", ")
        ));
    }
    // (Before anything else is sent: the other PC waits for it.)
    call.event(json!({ "kind": "hello", "protocol": LINK_TRAIN_PROTOCOL }));

    let blob = |name: &str| call.blobs.iter().find(|(n, _)| n == name).map(|(_, p)| p.clone());
    let zip_blob = blob("dataset.zip").ok_or("Missing dataset.zip upload")?;

    let work = crate::link::job_dir("train-host");
    let work_c = work.clone();
    let _remove_work = OnDrop(move || {
        let _ = std::fs::remove_dir_all(&work_c);
    });
    let ds_dir = work.join("dataset");
    krea2::extract_dataset_zip(&zip_blob, &ds_dir, krea2::DATASET_MAX_FILES, krea2::DATASET_MAX_BYTES)?;
    // A checkpoint to carry on from, under the extension the trainer reads
    // as plain tensors (the run checks it is one before loading it).
    let init_weights = match blob("init.safetensors") {
        Some(sent) => {
            let init = work.join("init.safetensors");
            std::fs::rename(&sent, &init)
                .or_else(|_| std::fs::copy(&sent, &init).map(|_| ()))
                .map_err(|e| format!("Couldn't keep the checkpoint to carry on from: {e}"))?;
            Some(init)
        }
        None => None,
    };
    let want_checkpoints = call.body.get("want_checkpoints").and_then(Value::as_bool).unwrap_or(false);

    let cancel = call.cancel_flag();
    let mut emit = |ev: EngineEvent| {
        match ev {
            EngineEvent::Stage(text) => {
                call.event(json!({ "kind": "stage", "text": text }));
            }
            EngineEvent::Log(text) => {
                call.event(json!({ "kind": "log", "text": text }));
            }
            EngineEvent::Progress { step, total_steps, loss, secs_per_step } => {
                call.event(json!({
                    "kind": "progress",
                    "step": step,
                    "total": total_steps,
                    "loss": loss,
                    "secs_per_step": secs_per_step,
                }));
            }
            EngineEvent::Preview { step, role, path } => {
                let fname = format!("preview_{step:06}_{}.png", role_index(role));
                let _ = call.blob(&fname, &path);
            }
            EngineEvent::Checkpoint { step, path } => {
                call.event(json!({
                    "kind": "log",
                    "text": format!("Saved checkpoint at step {step}"),
                }));
                // So a dropped connection doesn't cost the other PC the run.
                if want_checkpoints {
                    let _ = call.blob(&format!("ckpt_{step:06}.safetensors"), &path);
                }
            }
        }
        ctx.request_repaint();
    };
    let source = RunSource { dataset: DatasetSource::flat(&ds_dir), init_weights, continued_from: String::new() };
    let run = krea2::run_training(&source, &job, &gpu, RunFor::LinkPeer, &cancel, &mut emit)?;

    // `blob` returns once the file is sent, so the run can go right after.
    // What is sent is the LoRA as ComfyUI loads it.
    let sent = match &run.comfy_lora {
        Some(lora_path) => {
            call.event(json!({ "kind": "stage", "text": "Sending trained LoRA back…" }));
            call.event(json!({ "kind": "final", "step": run.final_step }));
            call.blob("final.safetensors", lora_path)
        }
        None => Ok(()),
    };
    krea2::discard_run(&run.run_dir);
    sent?;
    Ok(json!({
        "ok": true,
        "lora": job.lora_name,
        "gpu": gpu.label(),
        "final_step": run.final_step,
    }))
}

// ---------------------------------------------------------------------------
// Settings → AI Training tab UI + Live Preview Side-by-Side Inspector
// ---------------------------------------------------------------------------

/// Steps a finished run is trained on for when asked to go further.
const EXTRA_STEPS: u32 = 500;

/// How many past runs the tab lists (the newest).
const RUNS_SHOWN: usize = 10;

/// A label over a full-width text field (a prompt): beside it, the label and
/// its note were squeezed into a few words a line.
fn prompt_field(ui: &mut egui::Ui, id: &str, label: &str, note: &str, text: &mut String, hint_text: &str) {
    ui.label(egui::RichText::new(label).color(TEXT()).font(crate::settings::bold(13.5)));
    ui.add_space(3.0);
    ui.label(egui::RichText::new(note).color(MUTED()).size(12.0));
    ui.add_space(8.0);
    let width = ui.available_width();
    crate::settings::pill_field(ui, width, crate::emoji::TextEdit::singleline(text).id(egui::Id::new(id)).hint_text(hint_text));
}

/// A small text button without a frame ("Advanced settings…").
fn text_toggle(ui: &mut egui::Ui, label: &str, size: f32) -> bool {
    ui.add(egui::Button::new(egui::RichText::new(label).color(MUTED()).size(size)).frame(false))
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .clicked()
}

/// A size in GB, for "about 36 GB".
fn gb(bytes: u64) -> String {
    let gb = bytes as f64 / (1u64 << 30) as f64;
    if gb >= 10.0 { format!("{gb:.0} GB") } else { format!("{gb:.1} GB") }
}

/// Render the AI Training tab inside the Settings window (zero tab icons; uses
/// the unified Settings cards, pills, and segmented controls).
pub fn settings_tab(
    ui: &mut egui::Ui,
    settings: &mut crate::settings::Settings,
    train: &mut TrainState,
    current_folder: Option<&Path>,
) {
    use crate::settings::{
        accent_button, bold, button, hint, pill_choice, pill_field, pill_number, row, row_sep, row_with, section, segmented,
        segmented_centered, status_pill, toggle_row,
    };

    let base = settings.train.job.base;
    train.refresh_hw_if_needed(base, ui.ctx());
    if !train.scanned_once && !train.scanning_links {
        train.trigger_link_scan(settings.link.port, ui.ctx());
    }

    let source = settings.train.source();
    train.refresh_dataset_scan(&source, ui.ctx());
    let dataset_warning = train.dataset_warning(&settings.train.job.trigger_word);

    let resolved = train.resolve_target(&settings.train, settings.link.use_training);
    let plan = krea2::plan_for(base, train.local_gpu.vram_total_gb, train.local_gpu.backend, train.install.turbo());
    // Whether the place the next run would go to is ready for it.
    let target_ready = match &resolved {
        ResolvedTarget::Local(_) => train.install.ready(),
        ResolvedTarget::Remote(h) => h.training_ready,
        ResolvedTarget::Unavailable(_) => false,
    };

    // -----------------------------------------------------------------------
    // 1. Model & Compute (base model + Link Auto-VRAM Router)
    // -----------------------------------------------------------------------
    section(ui, "Model & compute", |ui| {
        let about_base = match base {
            BaseModel::Krea2 => "Trains on Krea 2 RAW (12.9B DiT) with anti-crunch locks; runs cleanly on Krea 2 Turbo.",
            BaseModel::ZImage => "Trains on Z-Image (base) for Z-Image Turbo in Generate. New here, and tried on far fewer cards than Krea 2.",
        };
        row_with(ui, "Base model", Some(about_base), 172.0, |ui| {
            let bases = [(BaseModel::Krea2, BaseModel::Krea2.label()), (BaseModel::ZImage, BaseModel::ZImage.label())];
            // (Not while one is being set up or trained: what is on screen is that one's.)
            ui.add_enabled_ui(!train.running && !train.setup_running, |ui| {
                segmented(ui, "train_base_model", &mut settings.train.job.base, &bases, 80.0);
            });
        });
        row_sep(ui);

        let here = crate::link::runs_here();
        let local_sub = if !here {
            "Trains on a PC connected through Link: training needs an NVIDIA or AMD card.".to_string()
        } else if train.local_gpu.can_train_krea2() {
            format!("{} — {}", train.local_gpu.label(), plan.tier_label)
        } else {
            format!(
                "{} — below the {MIN_KREA2_VRAM_LABEL} minimum; Link will look for the highest-VRAM PC.",
                train.local_gpu.label()
            )
        };
        row_with(ui, if here { "This PC" } else { "This computer" }, Some(&local_sub), PILL_W, |ui| {
            if !here {
                status_pill(ui, "Uses Link", MUTED());
            } else if train.local_gpu.can_train_krea2() {
                let shared = train.local_gpu.shares_memory();
                let pill = format!("{:.0} GB {}", train.local_gpu.vram_total_gb, if shared { "shared" } else { "VRAM" });
                status_pill(ui, &pill, GREEN);
            } else {
                status_pill(ui, "Low VRAM", AMBER);
            }
        });
        row_sep(ui);

        // Compute routing mode + Scan PCs.
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Where training runs").color(TEXT()).font(bold(13.0)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let busy = train.scanning_links;
                if crate::scan::pill(ui, if busy { "Scanning…" } else { "Scan PCs" }, crate::scan::Pill::Outline, None, !busy)
                    .clicked()
                {
                    train.trigger_link_scan(settings.link.port, ui.ctx());
                }
            });
        });
        ui.add_space(6.0);
        // (Where nothing trains here it's the best Link PC, or the one picked.)
        let modes: &[ComputeMode] = if here {
            &[ComputeMode::Auto, ComputeMode::MostVram, ComputeMode::LocalOnly, ComputeMode::SpecificLink]
        } else {
            if settings.train.compute_mode != ComputeMode::SpecificLink {
                settings.train.compute_mode = ComputeMode::Auto;
            }
            &[ComputeMode::Auto, ComputeMode::SpecificLink]
        };
        let modes: Vec<_> = modes.iter().map(|m| (*m, m.label())).collect();
        let mode_w = segment_width(ui, modes.len(), 96.0);
        segmented_centered(ui, "train_compute_mode", &mut settings.train.compute_mode, &modes, mode_w);
        ui.add_space(6.0);

        // Resolved active target banner.
        match &resolved {
            ResolvedTarget::Local(g) => {
                row_with(ui, "Selected PC", Some(&format!("This PC · {}", g.label())), PILL_W, |ui| {
                    status_pill(ui, "Local GPU", GREEN);
                });
            }
            ResolvedTarget::Remote(h) => {
                let ready_tag = if h.training_ready { "Ready" } else { "Needs setup on host" };
                row_with(
                    ui,
                    "Selected PC",
                    Some(&format!("{} via Link · {} · {ready_tag}", h.name, h.gpu_label())),
                    PILL_W,
                    |ui| {
                        status_pill(ui, &format!("{:.0} GB · Link", h.vram_gb), if h.training_ready { GREEN } else { AMBER });
                    },
                );
            }
            ResolvedTarget::Unavailable(why) => {
                ui.label(egui::RichText::new(why).color(AMBER).size(12.0));
            }
        }

        // Show discovered/paired Link PCs sorted by VRAM.
        if !train.link_hosts.is_empty() {
            ui.add_space(6.0);
            for h in train.link_hosts.clone() {
                ui.horizontal(|ui| {
                    let can_pick = settings.train.compute_mode == ComputeMode::SpecificLink && h.eligible();
                    let dot_col = if h.eligible() { GREEN } else if h.paired { AMBER } else { MUTED() };
                    // As tall as the two lines beside it, so the dot sits
                    // level with them and not above.
                    let (dot_r, _) = ui.allocate_exact_size(egui::vec2(8.0, 34.0), egui::Sense::hover());
                    ui.painter().circle_filled(dot_r.center(), 3.2, dot_col);
                    ui.add_space(4.0);
                    let state = if !h.paired {
                        "Unpaired — pair in Link"
                    } else if !h.shares_training {
                        "Training off on host"
                    } else if !h.training_ready {
                        "Setup needed on it"
                    } else {
                        "Ready"
                    };
                    // An unpaired PC doesn't say what GPU it has.
                    let about = if h.paired { format!("{} · {state}", h.gpu_label()) } else { state.to_string() };
                    // The button first, from the right; the PC's two lines
                    // get the rest of the width (and are cut short rather
                    // than pushing the button, and the card's edge, out).
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if can_pick {
                            let picked = settings.train.preferred_host_key == h.key;
                            if button(ui, if picked { "Selected" } else { "Use" }).clicked() {
                                settings.train.preferred_host_key = h.key.clone();
                            }
                        }
                        ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.add_space(1.0);
                            one_line(ui, &h.name, if h.eligible() { TEXT() } else { MUTED() }, 12.5);
                            one_line(ui, &about, MUTED(), 11.5);
                        });
                    });
                });
                ui.add_space(2.0);
            }
        }

        // Setup row (shown whenever training locally OR local setup isn't ready yet).
        if here && (matches!(resolved, ResolvedTarget::Local(_)) || !train.install.ready()) {
            row_sep(ui);
            let what = base.label();
            if train.setup_running {
                row_with(ui, &format!("Setting up {what} trainer"), Some(&train.setup_stage), 104.0, |ui| {
                    // (Laid out from the right: the button, then the spinner before it.)
                    if button(ui, "Cancel").clicked() {
                        train.setup_cancel.store(true, Ordering::SeqCst);
                    }
                    ui.add(egui::Spinner::new().size(14.0).color(MUTED()));
                });
            } else if train.install.ready() {
                let ready_note = match base {
                    BaseModel::Krea2 if plan.preview_mode.is_turbo() => {
                        "Krea 2 RAW, Qwen3-VL 4B, Qwen-Image VAE, and Turbo previews ready."
                    }
                    BaseModel::Krea2 => "Krea 2 RAW, Qwen3-VL 4B, and Qwen-Image VAE ready.",
                    BaseModel::ZImage => "Z-Image base, Qwen3 4B, and the Z-Image VAE ready.",
                };
                row_with(ui, "Local trainer", Some(ready_note), PILL_W, |ui| {
                    status_pill(ui, "Ready", GREEN);
                });
                // Previews the way Generate draws them, for any card: a
                // small extra download, offered rather than taken.
                if base == BaseModel::Krea2 && !plan.preview_mode.is_turbo() && !train.running {
                    row_sep(ui);
                    row_with(
                        ui,
                        "Turbo previews",
                        Some("Previews in 8 steps, the way Generate draws them — now they take 24 slow steps. About 470 MB."),
                        84.0,
                        |ui| {
                            if button(ui, "Get").clicked() {
                                train.start_local_setup(SetupPlan { base, turbo_lora: true, turbo_dit: false }, ui.ctx());
                            }
                        },
                    );
                }
            } else {
                // What is missing goes under the row, the card's whole width:
                // beside the button it was a column a few words wide.
                let setup = SetupPlan::for_base(base);
                row(ui, "Local trainer setup", None, |ui| {
                    if accent_button(ui, &format!("Set up {what}")).clicked() {
                        train.start_local_setup(setup, ui.ctx());
                    }
                });
                ui.add_space(4.0);
                hint(
                    ui,
                    &format!(
                        "Still to download: {} — about {} in all.",
                        train.install.missing_summary().join(", "),
                        gb(train.install.bytes_to_download(setup))
                    ),
                );
            }
            if let Some(err) = &train.setup_error {
                ui.add_space(4.0);
                ui.label(egui::RichText::new(err).color(RED).size(12.0));
            }
        }
    });

    // -----------------------------------------------------------------------
    // 2. Dataset & Quality Preset
    // -----------------------------------------------------------------------
    section(ui, "Dataset & quality", |ui| {
        // Both buttons need more room than a row's usual control; the folder
        // goes on its own line under them, where a long path has the card's
        // whole width (and is cut short, not wrapped letter by letter).
        let buttons_w = if current_folder.is_some() { 232.0 } else { 96.0 };
        row_with(ui, "Training images", None, buttons_w, |ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            if let Some(cur) = current_folder
                && button(ui, "Use open folder").clicked()
            {
                settings.train.dataset_folder = cur.display().to_string();
            }
            if button(ui, "Browse…").clicked()
                && let Some(d) = rfd::FileDialog::new().pick_folder()
            {
                settings.train.dataset_folder = d.display().to_string();
            }
        });
        ui.add_space(4.0);
        let folder = settings.train.dataset_folder.trim();
        if folder.is_empty() {
            hint(ui, "Choose a folder of images (with optional .txt or .caption captions).");
        } else {
            one_line(ui, folder, MUTED(), 12.0);
        }

        if let Some(scan) = &train.dataset_scan {
            ui.add_space(4.0);
            let mut summary = format!(
                "{} image{} · {} captioned",
                scan.image_count,
                if scan.image_count == 1 { "" } else { "s" },
                scan.captioned_count
            );
            if scan.captioned_count > 0 {
                summary.push_str(&format!(" ({} in sentences)", scan.sentence_count));
            }
            let col = if scan.usable_count() >= 8 && dataset_warning.is_none() { GREEN } else { AMBER };
            ui.label(egui::RichText::new(summary).color(col).size(12.0));
            if let Some(w) = &dataset_warning {
                hint(ui, w);
            }
            // What a look at the images themselves found.
            for note in scan.notes() {
                hint(ui, &note);
            }
        }
        row_sep(ui);
        toggle_row(
            ui,
            "Include subfolders",
            Some("Also train on the images in this folder's own folders."),
            &mut settings.train.include_subfolders,
        );

        // Captions written by the chat model.
        let has_images = train.dataset_scan.as_ref().is_some_and(|s| s.usable_count() > 0);
        if crate::llm::BUILT_WITH_LLM && (has_images || train.caption.is_some()) {
            row_sep(ui);
            let mut stop = false;
            let mut start = None;
            if let Some(job) = &train.caption {
                let doing = match &job.current {
                    Some((_, ask)) if ask.wrote() => "writing…",
                    Some((_, ask)) if !ask.status().is_empty() => ask.status(),
                    _ => "starting…",
                };
                let sub = format!("Image {} of {} · {doing}", job.next.max(1), job.images.len());
                row_with(ui, "Writing captions", Some(&sub), 104.0, |ui| {
                    if button(ui, "Stop").clicked() {
                        stop = true;
                    }
                    ui.add(egui::Spinner::new().size(14.0).color(MUTED()));
                });
            } else {
                let all_written = train.dataset_scan.as_ref().is_some_and(|s| s.sentence_count >= s.usable_count());
                let label = if all_written { "Rewrite all" } else { "Write captions" };
                row_with(ui, "Captions", None, 132.0, |ui| {
                    ui.add_enabled_ui(!train.running && !train.caption_listing, |ui| {
                        if button(ui, label).clicked() {
                            start = Some(all_written);
                        }
                    });
                });
                ui.add_space(4.0);
                hint(
                    ui,
                    "The chat model describes each image in a sentence or two — what Krea 2 learns best from. Saved as .caption files beside the images; your .txt tags are left as they are.",
                );
            }
            if stop {
                train.stop_captions();
            }
            if let Some(redo_all) = start {
                train.start_captions(&source, &settings.train.job, redo_all, ui.ctx());
            }
            match &train.caption_note {
                Some(Ok(note)) => hint(ui, note),
                Some(Err(why)) => {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(why).color(RED).size(12.0));
                }
                None => {}
            }
        }

        row_sep(ui);
        row_with(ui, "LoRA name", Some("Saved into ComfyUI's LoRAs folder when finished."), 190.0, |ui| {
            pill_field(
                ui,
                182.0,
                // Ids of their own, not the next automatic one: the note above
                // (about the trigger word) comes and goes as one is typed, and
                // each time it did the automatic ids below it moved on by one
                // — the field being typed in lost the keyboard mid-word.
                crate::emoji::TextEdit::singleline(&mut settings.train.job.lora_name)
                    .id(egui::Id::new("train_lora_name"))
                    .hint_text("my_character"),
            );
        });
        row_sep(ui);
        row_with(ui, "Trigger word", Some("Short unique word used in prompts (e.g. ohwx)."), 190.0, |ui| {
            pill_field(
                ui,
                182.0,
                crate::emoji::TextEdit::singleline(&mut settings.train.job.trigger_word)
                    .id(egui::Id::new("train_trigger_word"))
                    .hint_text("sks"),
            );
        });
        row_sep(ui);

        ui.label(egui::RichText::new("Training preset").color(TEXT()).font(bold(13.0)));
        ui.add_space(6.0);
        let presets = [
            (TrainPreset::Character, TrainPreset::Character.label()),
            (TrainPreset::Style, TrainPreset::Style.label()),
            (TrainPreset::Object, TrainPreset::Object.label()),
            (TrainPreset::MaxDetail, TrainPreset::MaxDetail.label()),
        ];
        let mut preset = settings.train.job.preset;
        let preset_w = segment_width(ui, presets.len(), 96.0);
        if segmented_centered(ui, "train_preset", &mut preset, &presets, preset_w) {
            settings.train.job.apply_preset(preset);
        }
        ui.add_space(4.0);
        hint(ui, settings.train.job.preset.hint());

        row_sep(ui);
        toggle_row(
            ui,
            "Live preview while training",
            Some("Generates fixed-seed Subject, New Scene, and Control previews so you can judge quality live."),
            &mut settings.train.job.live_previews,
        );
        if base == BaseModel::Krea2 {
            row_sep(ui);
            toggle_row(
                ui,
                "Anti-crunch Krea 2 Turbo lock",
                Some("Freezes boundary & timestep layers so trained LoRAs stay crisp without edge noise on Krea 2 Turbo."),
                &mut settings.train.job.anti_crunch,
            );
        }

        // Collapsible advanced tuning.
        row_sep(ui);
        if text_toggle(ui, if train.advanced_open { "Hide advanced settings" } else { "Advanced settings…" }, 12.0) {
            train.advanced_open = !train.advanced_open;
        }
        if train.advanced_open {
            let job = &mut settings.train.job;
            ui.add_space(6.0);
            // Number boxes in the look of the window's other fields; a row
            // keeps only as much room for one as it needs, the text gets the rest.
            row_with(ui, "Total steps", Some("Character: 1200–2000 · Max Detail: 2500."), 96.0, |ui| {
                pill_number(ui, 88.0, egui::DragValue::new(&mut job.steps).range(100..=6000).speed(50));
            });
            row_sep(ui);
            row_with(ui, "Preview every", Some("Steps between live preview snapshots."), 96.0, |ui| {
                pill_number(ui, 88.0, egui::DragValue::new(&mut job.preview_every).range(50..=1000).speed(25));
            });
            row_sep(ui);
            row_with(
                ui,
                "Checkpoint every",
                Some("Steps between saved checkpoints. Auto saves one with each preview."),
                96.0,
                |ui| {
                    pill_number(
                        ui,
                        88.0,
                        egui::DragValue::new(&mut job.checkpoint_every)
                            .range(0..=2000)
                            .speed(25)
                            .custom_formatter(|v, _| if v < 1.0 { "Auto".to_string() } else { format!("{v:.0}") })
                            .custom_parser(|text| text.trim().parse::<f64>().ok().or(Some(0.0))),
                    );
                },
            );
            row_sep(ui);
            row_with(ui, "Learning rate", Some("Default 1e-4 (use 5e-5 if previews look over-baked)."), 110.0, |ui| {
                pill_number(
                    ui,
                    102.0,
                    egui::DragValue::new(&mut job.learning_rate).range(1e-5..=5e-4).speed(5e-6).fixed_decimals(5),
                );
            });
            row_sep(ui);
            row_with(ui, "LoRA rank / alpha", Some("Krea 2 official default is 32 / 32."), 150.0, |ui| {
                // Laid out from the right, so alpha goes in first to read
                // "rank / alpha" like the label.
                ui.spacing_mut().item_spacing.x = 6.0;
                pill_number(ui, 62.0, egui::DragValue::new(&mut job.alpha).range(4..=128).speed(4));
                ui.label(egui::RichText::new("/").color(MUTED()));
                pill_number(ui, 62.0, egui::DragValue::new(&mut job.rank).range(8..=128).speed(4));
            });
            row_sep(ui);
            row_with(ui, "Max bucket resolution", Some("1024px gives the sharpest eyes, hair, and textures."), 166.0, |ui| {
                let res_opts = [(768u32, "768px"), (1024u32, "1024px")];
                segmented(ui, "train_res", &mut job.resolution, &res_opts, 76.0);
            });
            row_sep(ui);
            row_with(ui, "Repeats", Some("Copies of each image per pass. Adds no training: Total steps sets that."), 96.0, |ui| {
                pill_number(ui, 88.0, egui::DragValue::new(&mut job.repeats).range(1..=20).speed(0.1));
            });
            row_sep(ui);
            row_with(ui, "Batch size", Some("Images per step. More is smoother and needs more VRAM."), 96.0, |ui| {
                pill_number(ui, 88.0, egui::DragValue::new(&mut job.batch_size).range(1..=8).speed(0.05));
            });
            row_sep(ui);
            row_with(
                ui,
                "Gradient accumulation",
                Some("Steps added up before the weights change: a bigger batch without the VRAM."),
                96.0,
                |ui| {
                    pill_number(ui, 88.0, egui::DragValue::new(&mut job.grad_accum).range(1..=16).speed(0.05));
                },
            );
            row_sep(ui);
            row_with(ui, "Optimizer", Some("Auto: AdamW 8-bit on NVIDIA, AdamW elsewhere."), 140.0, |ui| {
                let optimizers = [
                    (Optimizer::Auto, Optimizer::Auto.label()),
                    (Optimizer::AdamW, Optimizer::AdamW.label()),
                    (Optimizer::AdamW8bit, Optimizer::AdamW8bit.label()),
                    (Optimizer::Adafactor, Optimizer::Adafactor.label()),
                ];
                pill_choice(ui, "train_optimizer", 132.0, &mut job.optimizer, &optimizers);
            });
            row_sep(ui);
            row_with(ui, "Network dropout", Some("0 is off. 0.05–0.1 can help a small set generalise."), 96.0, |ui| {
                pill_number(
                    ui,
                    88.0,
                    egui::DragValue::new(&mut job.network_dropout).range(0.0..=0.5).speed(0.005).fixed_decimals(2),
                );
            });
            row_sep(ui);
            row_with(ui, "Seed", Some("The same seed and settings train the same LoRA."), 110.0, |ui| {
                pill_number(ui, 102.0, egui::DragValue::new(&mut job.seed).speed(1));
            });
            if base == BaseModel::Krea2 {
                row_sep(ui);
                toggle_row(
                    ui,
                    "Turbo previews",
                    Some("Draw previews in 8 steps, as Generate does. Off: 24-step RAW previews, slower."),
                    &mut job.turbo_previews,
                );
                // The whole Turbo model is only worth its size where the
                // card trains without block swap; the small Turbo LoRA does
                // nearly the same everywhere.
                if plan.blocks_to_swap == 0 && train.install.ready() && train.install.turbo_dit.is_none() {
                    row_sep(ui);
                    let mut get = false;
                    row_with(
                        ui,
                        "Full Turbo model",
                        Some("Optional: previews with the very model Generate uses. About 26 GB."),
                        84.0,
                        |ui| {
                            ui.add_enabled_ui(!train.running && !train.setup_running, |ui| {
                                get = button(ui, "Get").clicked();
                            });
                        },
                    );
                    if get {
                        train.start_local_setup(SetupPlan { base, turbo_lora: true, turbo_dit: true }, ui.ctx());
                    }
                }
            }
            row_sep(ui);
            // The three prompts previews are drawn from, each under its label.
            let job = &mut settings.train.job;
            prompt_field(
                ui,
                "train_prompt_subject",
                "Subject preview prompt",
                "With the trigger word. Optional — leave blank for an automatic prompt.",
                &mut job.prompt_subject,
                "Auto from trigger…",
            );
            ui.add_space(10.0);
            prompt_field(
                ui,
                "train_prompt_scene",
                "New scene preview prompt",
                "The trigger word somewhere the images never were: shows whether the LoRA follows a prompt.",
                &mut job.prompt_scene,
                "Auto from trigger…",
            );
            ui.add_space(10.0);
            prompt_field(
                ui,
                "train_prompt_control",
                "Control preview prompt",
                "Without the trigger word: should stay as it was at Step 0. If it drifts, the LoRA is bleeding.",
                &mut job.prompt_control,
                "Auto…",
            );
        }
    });

    // -----------------------------------------------------------------------
    // 3. Live Training, Quality Verdict & Live Previews
    // -----------------------------------------------------------------------
    section(ui, "Live training & preview", |ui| {
        let can_start = !train.running
            && !train.setup_running
            && train.caption.is_none()
            && train.dataset_scan.as_ref().is_some_and(|s| s.usable_count() > 0)
            && target_ready;

        ui.horizontal(|ui| {
            if train.running {
                if crate::scan::pill(ui, "Stop & keep checkpoint", crate::scan::Pill::Outline, None, true).clicked() {
                    train.run_cancel.store(true, Ordering::SeqCst);
                }
                ui.add_space(6.0);
                ui.add(egui::Spinner::new().size(14.0).color(MUTED()));
            } else {
                let label = format!("Start {} training", base.label());
                if crate::scan::pill(ui, &label, crate::scan::Pill::Accent, None, can_start).clicked() {
                    train.start_training(&settings.train, resolved.clone(), None, ui.ctx());
                }
                if !train.previews.is_empty() {
                    ui.add_space(6.0);
                    if button(ui, "Compare previews").clicked() {
                        train.lightbox_open = true;
                    }
                }
            }
        });

        if let Some(err) = &train.error {
            ui.add_space(6.0);
            ui.label(egui::RichText::new(err).color(RED).size(12.0));
        }

        // Progress bar + live stats.
        if train.running || train.step > 0 || train.last_outcome.is_some() {
            ui.add_space(8.0);
            let frac = if train.total_steps > 0 {
                (train.step as f32 / train.total_steps as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ui.add(
                egui::ProgressBar::new(frac)
                    .desired_height(8.0)
                    .corner_radius(egui::CornerRadius::same(4)),
            );
            ui.add_space(6.0);
            // What it is doing, then the numbers, each on its own line: side
            // by side they ran into each other as soon as the stage was a
            // long one ("Generating live preview (step 750)…").
            ui.label(egui::RichText::new(&train.stage).color(TEXT()).size(12.0));
            let mut stats = format!("Step {} / {}", train.step, train.total_steps);
            if let Some(sps) = train.secs_per_step {
                let rem = train.total_steps.saturating_sub(train.step) as f32 * sps;
                let eta = if rem >= 3600.0 {
                    format!("{:.1}h left", rem / 3600.0)
                } else {
                    format!("{:.0}m left", (rem / 60.0).ceil())
                };
                if train.running {
                    stats.push_str(&format!(" · {sps:.1}s/step · {eta}"));
                }
            }
            // Where it runs, on the same wrapping line (beside the Stop
            // button it didn't fit and was cut off).
            if !train.running_on.is_empty() {
                stats.push_str(&format!(" · {}", train.running_on));
            }
            ui.add_space(1.0);
            ui.label(egui::RichText::new(stats).color(MUTED()).size(11.5));

            // Health Verdict Card ("Is training turning out good or not?")
            ui.add_space(8.0);
            let verdict_col = grade_color(train.health.grade);
            egui::Frame::new()
                .fill(verdict_col.gamma_multiply(0.10))
                .stroke(egui::Stroke::new(1.0_f32, verdict_col.gamma_multiply(0.35)))
                .corner_radius(egui::CornerRadius::same(10))
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        // The grade in words only. It is an estimate from the
                        // loss curve and how far the previews have moved from
                        // step 0 — it can't see likeness — so no score out of
                        // 100 that reads like a measurement.
                        let about = "An estimate from the loss curve and how far the previews have moved from step 0. It can't see likeness — judge the previews yourself.";
                        let about = match train.health.score {
                            Some(sc) => format!("{about} (Estimate: {sc}/100.)"),
                            None => about.to_string(),
                        };
                        ui.scope(|ui| status_pill(ui, train.health.grade.label(), verdict_col)).response.on_hover_text(about);
                        if let Some(ema) = train.health.ema_loss {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(egui::RichText::new(format!("Loss {ema:.3}")).color(MUTED()).size(11.5));
                            });
                        }
                    });
                    if !train.health.summary.is_empty() {
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new(&train.health.summary).color(TEXT()).size(12.0));
                    }
                    if !train.health.advice.is_empty() {
                        ui.add_space(2.0);
                        ui.label(egui::RichText::new(&train.health.advice).color(MUTED()).size(11.5));
                    }
                    if train.losses.len() >= 3 {
                        ui.add_space(6.0);
                        draw_loss_sparkline(ui, &train.losses, verdict_col);
                    }
                });
        }

        // Live preview strip inside the tab!
        if !train.previews.is_empty() {
            ui.add_space(10.0);
            let mut steps: Vec<u32> = train.previews.iter().map(|p| p.step).collect();
            steps.sort();
            steps.dedup();
            let active_step = train
                .selected_step
                .filter(|s| steps.contains(s))
                .unwrap_or_else(|| *steps.last().unwrap_or(&0));

            ui.label(egui::RichText::new("Live previews").color(TEXT()).font(bold(12.5)));
            ui.add_space(6.0);
            if let Some(picked) = step_chips(ui, &steps, active_step) {
                train.selected_step = Some(picked);
            }
            ui.add_space(8.0);

            let at_step: Vec<PreviewSnapshot> = train
                .previews
                .iter()
                .filter(|p| p.step == active_step)
                .cloned()
                .collect();
            let cols = at_step.len().clamp(1, 3);
            // An equal share of the card each, whatever is left of it: a
            // floor of 110 was two points more than three of them had here.
            let tile_w = ((ui.available_width() - (cols as f32 - 1.0) * 8.0) / cols as f32).floor().clamp(48.0, 180.0);

            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                for snap in &at_step {
                    ui.vertical(|ui| {
                        ui.set_width(tile_w);
                        if let Some(tex) = train.preview_texture(ui.ctx(), &snap.path) {
                            let img_resp = ui
                                .add(
                                    egui::Image::new((tex, egui::vec2(tile_w, tile_w)))
                                        .corner_radius(egui::CornerRadius::same(8))
                                        .sense(egui::Sense::click()),
                                )
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text("Click to compare Step 0 vs. trained checkpoint side-by-side");
                            if img_resp.clicked() {
                                train.selected_role = snap.role;
                                train.selected_step = Some(snap.step);
                                train.lightbox_open = true;
                            }
                        } else {
                            preview_placeholder(ui, tile_w, 8);
                        }
                        ui.add_space(3.0);
                        let delta_note = match snap.metrics.delta_vs_baseline {
                            Some(d) => format!("{} · Δ {:.0}%", role_word(snap.role), d * 100.0),
                            None => role_word(snap.role).to_string(),
                        };
                        ui.label(egui::RichText::new(delta_note).color(MUTED()).size(11.0));
                    });
                }
            });
        }

        // The checkpoints the run saved: any of them can be the LoRA, and a
        // run that stopped early can go on from one.
        if !train.checkpoints.is_empty() && train.shown.is_some() {
            ui.add_space(10.0);
            ui.label(egui::RichText::new("Checkpoints").color(TEXT()).font(bold(12.5)));
            ui.add_space(2.0);
            hint(ui, "The LoRA as it was at each step. If the later previews look overcooked, save an earlier one.");
            ui.add_space(6.0);
            let picked = train.picked_checkpoint().cloned();
            let mut pick = None;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                for saved in &train.checkpoints {
                    let label = if saved.is_final { "Final".to_string() } else { saved.step.to_string() };
                    let chosen = picked.as_ref().is_some_and(|p| p.path == saved.path);
                    if chip(ui, &label, chosen).on_hover_text(format!("Step {}", saved.step)).clicked() {
                        pick = Some(saved.path.clone());
                    }
                }
            });
            if let Some(path) = pick {
                train.checkpoint_pick = Some(path);
                train.checkpoint_note = None;
            }
            ui.add_space(8.0);
            let carry = if train.running { None } else { train.carry_on_plan() };
            let mut go_on = false;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                if train.installing_checkpoint {
                    ui.add(egui::Spinner::new().size(14.0).color(MUTED()));
                } else if button(ui, "Save as LoRA")
                    .on_hover_text("Copies this checkpoint into ComfyUI's LoRAs under its own name (name_step250).")
                    .clicked()
                {
                    train.install_picked_checkpoint(ui.ctx());
                }
                if let Some(carry) = &carry {
                    let label = if carry.extends {
                        format!("Train {} more steps", carry.job.steps)
                    } else {
                        format!("Continue from step {}", carry.from.step)
                    };
                    let ready = target_ready && !train.setup_running && train.caption.is_none();
                    let what = if carry.extends {
                        format!(
                            "Starts a new run from this LoRA for {} more steps, at a gentler learning rate, on the PC selected above. Its LoRA is saved beside this one.",
                            carry.job.steps
                        )
                    } else {
                        format!(
                            "Starts a new run from this checkpoint for the {} steps left, on the PC selected above.",
                            carry.job.steps
                        )
                    };
                    go_on = crate::scan::pill(ui, &label, crate::scan::Pill::Outline, None, ready).on_hover_text(what).clicked();
                }
            });
            if go_on && let Some(carry) = carry {
                train.start_training(&settings.train, resolved.clone(), Some(carry), ui.ctx());
            }
            match &train.checkpoint_note {
                Some(Ok(note)) => hint(ui, note),
                Some(Err(why)) => {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(why).color(RED).size(12.0));
                }
                None => {}
            }
        }

        // Finished output card.
        if let Some(out) = train.last_outcome.clone() {
            ui.add_space(8.0);
            row_sep(ui);
            // The file's name, not its whole path: a path has nowhere to
            // break and came out a few letters a line. Open folder shows where.
            let file = |p: &PathBuf| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let made_for = train.shown.as_ref().map_or(base, |s| s.job.base).label();
            let sub = match (&out.installed_to_comfy, &out.final_lora) {
                (Some(p), _) => format!("{} — ready in Generate → {made_for}.", file(p)),
                (None, Some(p)) => format!("{} — in the run's folder · ran on {}.", file(p), out.ran_on),
                (None, None) => format!("Ran on {}.", out.ran_on),
            };
            row_with(ui, "Trained LoRA", Some(&sub), 118.0, |ui| {
                if let Some(dir) = &out.output_dir
                    && button(ui, "Open folder").clicked()
                {
                    open_in_file_manager(dir);
                }
            });
        }

        // Optional collapsible log tail.
        if !train.logs.is_empty() {
            ui.add_space(6.0);
            if text_toggle(ui, if train.logs_open { "Hide trainer log" } else { "Show trainer log…" }, 11.5) {
                train.logs_open = !train.logs_open;
            }
            if train.logs_open {
                egui::Frame::new()
                    .fill(PANEL())
                    .stroke(egui::Stroke::new(1.0_f32, EDGE()))
                    .corner_radius(egui::CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical().max_height(140.0).stick_to_bottom(true).show(ui, |ui| {
                            for line in &train.logs {
                                ui.label(egui::RichText::new(line).monospace().size(10.5).color(MUTED()));
                            }
                        });
                    });
            }
        }
    });

    // -----------------------------------------------------------------------
    // 4. Past runs: what is kept on disk, to look at again or carry on
    // -----------------------------------------------------------------------
    if !train.runs.is_empty() {
        section(ui, "Past runs", |ui| {
            let mut open = None;
            let mut delete = None;
            let shown: Vec<RunInfo> = train.runs.iter().take(RUNS_SHOWN).cloned().collect();
            for (i, run) in shown.iter().enumerate() {
                if i > 0 {
                    row_sep(ui);
                }
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        // A run that is training now can be neither.
                        if !run.busy {
                            let asked = train.confirm_delete.as_deref() == Some(run.dir.as_path());
                            if asked {
                                if crate::settings::danger_button(ui, "Delete?").clicked() {
                                    delete = Some(run.clone());
                                }
                            } else if button(ui, "Delete")
                                .on_hover_text("Deletes this run's checkpoints and previews. LoRAs already saved to ComfyUI stay.")
                                .clicked()
                            {
                                train.confirm_delete = Some(run.dir.clone());
                            }
                            ui.add_enabled_ui(!train.running, |ui| {
                                if button(ui, "Open").clicked() {
                                    open = Some(run.clone());
                                }
                            });
                        }
                        ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.add_space(1.0);
                            one_line(ui, &format!("{} · {}", run.name, run.when), TEXT(), 12.5);
                            let steps = if run.total_steps > 0 {
                                format!("step {} / {}", run.last_step, run.total_steps)
                            } else {
                                format!("step {}", run.last_step)
                            };
                            let saved = run.checkpoints.len();
                            let mut about = format!(
                                "{} · {steps} · {saved} checkpoint{}",
                                if run.busy { "Training now" } else { run.status.label() },
                                if saved == 1 { "" } else { "s" }
                            );
                            if run.remote {
                                about.push_str(" · via Link");
                            }
                            let col = if run.status == RunStatus::Failed && !run.busy { AMBER } else { MUTED() };
                            one_line(ui, &about, col, 11.5);
                        });
                    });
                });
            }
            if train.runs.len() > RUNS_SHOWN {
                hint(ui, &format!("And {} older.", train.runs.len() - RUNS_SHOWN));
            }
            if let Some(note) = &train.history_note {
                ui.add_space(4.0);
                ui.label(egui::RichText::new(note).color(RED).size(12.0));
            }
            if let Some(run) = open {
                train.confirm_delete = None;
                train.open_run(&run, ui.ctx());
            }
            if let Some(run) = delete {
                train.confirm_delete = None;
                train.delete_run(&run, ui.ctx());
            }
        });
    }
}

/// Asked when the window's close button is clicked while a run or a setup is
/// going: closing the app ends it.
pub fn close_dialog(ctx: &egui::Context, train: &mut TrainState) {
    if !train.close_asked {
        return;
    }
    // It ended while the question was up: nothing left to ask.
    if !train.running && !train.setup_running {
        train.close_asked = false;
        return;
    }
    let (title, about, stay) = if train.running {
        (
            "A LoRA is still training",
            "Closing the app stops it. The checkpoints saved so far are kept — open the run under Past runs later to save one as a LoRA or carry on from it.",
            "Keep training",
        )
    } else {
        (
            "Training setup is still running",
            "Closing the app stops it. What is already downloaded is kept, and setup carries on from there next time.",
            "Keep going",
        )
    };
    let mut stay_open = ctx.input(|i| i.key_pressed(egui::Key::Escape));
    let mut leave = false;
    egui::Window::new(title)
        .id(egui::Id::new("train_close_while_running"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .order(egui::Order::Foreground)
        .frame(crate::settings::fresh_window_frame())
        .show(ctx, |ui| {
            crate::settings::begin_main_look();
            ui.set_width(340.0);
            if crate::settings::tab_header(ui, title, about) {
                stay_open = true;
            }
            ui.add_space(12.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if crate::settings::danger_button(ui, "Stop and close").clicked() {
                    leave = true;
                }
                if crate::settings::button(ui, stay).clicked() {
                    stay_open = true;
                }
            });
            crate::settings::end_main_look();
        });
    if leave {
        train.close_asked = false;
        train.close_confirmed = true;
        train.run_cancel.store(true, Ordering::SeqCst);
        train.setup_cancel.store(true, Ordering::SeqCst);
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    } else if stay_open {
        train.close_asked = false;
        crate::save_place::stay();
    }
}

/// The comparison window: Step 0 (before any training) beside any later
/// step of the same prompt and seed, large enough to judge skin, hair and
/// texture. Drawn like the app's other windows (their frame, header and
/// close button) and sized to the screen, so nothing in it is cut off.
pub fn preview_window(ctx: &egui::Context, train: &mut TrainState) {
    if !train.lightbox_open || train.previews.is_empty() {
        return;
    }
    let screen = ctx.content_rect();
    // The frame's 18-point margins and 1-point edge, both sides.
    const FRAME: f32 = 2.0 * (18.0 + 1.0);
    const GAP: f32 = 14.0;
    // Two square pictures side by side: as large as the screen allows in
    // both directions (the header, the chips and the lines of text around
    // them take about 190 points of the height), up to 390 a side.
    let by_width = (screen.width() - 64.0 - FRAME - GAP) / 2.0;
    let by_height = screen.height() - 64.0 - FRAME - 190.0;
    let side = by_width.min(by_height).clamp(140.0, 390.0).floor();
    let width = side * 2.0 + GAP;

    let mut close = ctx.input(|i| i.key_pressed(egui::Key::Escape));
    egui::Window::new("Compare previews")
        .id(egui::Id::new("krea2_train_preview_lightbox"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .order(egui::Order::Foreground)
        .frame(crate::settings::fresh_window_frame())
        .show(ctx, |ui| {
            crate::settings::begin_main_look();
            ui.set_width(width);
            if crate::settings::tab_header(ui, "Compare previews", "Same prompt and seed, before training and after.") {
                close = true;
            }

            let mut steps: Vec<u32> = train.previews.iter().map(|p| p.step).collect();
            steps.sort();
            steps.dedup();
            let active_step = train
                .selected_step
                .filter(|s| steps.contains(s))
                .unwrap_or_else(|| *steps.last().unwrap_or(&0));

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                for role in [PromptRole::Subject, PromptRole::NewScene, PromptRole::Control] {
                    if chip(ui, role.label(), train.selected_role == role).clicked() {
                        train.selected_role = role;
                    }
                }
            });
            ui.add_space(8.0);
            if let Some(picked) = step_chips(ui, &steps, active_step) {
                train.selected_step = Some(picked);
            }

            ui.add_space(12.0);
            let role = train.selected_role;
            let base = train.previews.iter().find(|p| p.step == 0 && p.role == role).cloned();
            let curr = train.previews.iter().find(|p| p.step == active_step && p.role == role).cloned();
            let radius = egui::CornerRadius::same(12);
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = GAP;
                for (title, snap, missing) in [
                    ("Step 0 · before training".to_string(), &base, "No Step 0 picture for this prompt."),
                    (format!("Step {active_step}"), &curr, "No picture at this step for this prompt."),
                ] {
                    ui.vertical(|ui| {
                        ui.set_width(side);
                        ui.label(egui::RichText::new(title).color(TEXT()).font(crate::settings::bold(12.5)));
                        ui.add_space(6.0);
                        match snap {
                            Some(snap) => match train.preview_texture(ui.ctx(), &snap.path) {
                                Some(tex) => {
                                    ui.add(egui::Image::new((tex, egui::vec2(side, side))).corner_radius(radius));
                                }
                                None => preview_placeholder(ui, side, 12),
                            },
                            None => {
                                // The same square, so the two columns line up.
                                let (rect, _) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::hover());
                                ui.painter().rect_filled(rect, radius, PANEL());
                                ui.painter().text(
                                    rect.center(),
                                    egui::Align2::CENTER_CENTER,
                                    missing,
                                    egui::FontId::proportional(12.0),
                                    MUTED(),
                                );
                            }
                        }
                    });
                }
            });
            // How far the later picture has moved from Step 0, under both.
            let change = curr.as_ref().and_then(|c| c.metrics.delta_vs_baseline);
            ui.add_space(8.0);
            let note = match change {
                Some(d) => format!("{:.0}% of the picture changed from Step 0.", d * 100.0),
                None => "Pick a later step to compare it with Step 0.".to_string(),
            };
            ui.label(egui::RichText::new(note).color(MUTED()).size(12.0));
            crate::settings::end_main_look();
        });
    if close {
        train.lightbox_open = false;
    }
}

fn grade_color(g: HealthGrade) -> egui::Color32 {
    match g {
        HealthGrade::WarmingUp => BLUE,
        HealthGrade::Great => GREEN,
        HealthGrade::Learning => BLUE,
        HealthGrade::WatchOverfit => AMBER,
        HealthGrade::NeedsAttention => RED,
    }
}

/// Compact live loss curve sparkline rendered directly with egui's painter.
fn draw_loss_sparkline(ui: &mut egui::Ui, losses: &[(u32, f32)], color: egui::Color32) {
    let w = ui.available_width().max(80.0);
    let h = 42.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let valid: Vec<f32> = losses.iter().map(|(_, l)| *l).filter(|l| l.is_finite()).collect();
    if valid.len() < 2 {
        return;
    }
    let min_v = valid.iter().copied().fold(f32::INFINITY, f32::min);
    let max_v = valid.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = (max_v - min_v).max(0.02);

    let p = ui.painter();
    p.rect_filled(rect, egui::CornerRadius::same(6), PANEL().gamma_multiply(0.65));
    let pad = 4.0;
    let inner = rect.shrink(pad);
    let pts: Vec<egui::Pos2> = valid
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let x = inner.left() + (i as f32 / (valid.len() - 1) as f32) * inner.width();
            let t = ((v - min_v) / span).clamp(0.0, 1.0);
            let y = inner.bottom() - t * inner.height();
            egui::pos2(x, y)
        })
        .collect();
    p.add(egui::Shape::line(pts, egui::Stroke::new(1.8_f32, color)));
}

fn open_in_file_manager(dir: &Path) {
    #[cfg(windows)]
    let _ = std::process::Command::new("explorer").arg(dir).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(dir).spawn();
    #[cfg(target_os = "linux")]
    let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_mode_picks_highest_vram_link_pc_when_local_vram_is_too_low() {
        let mut st = TrainState::new();
        st.local_gpu = LocalGpu {
            name: Some("RTX 4060".into()),
            vram_total_gb: 8.0,
            vram_free_gb: 7.0,
            backend: gpu::GpuBackend::Cuda,
        };
        st.link_hosts = vec![
            crate::link::TrainingHost {
                key: "aa".into(),
                name: "LivingRoom-4070".into(),
                addr: "192.168.1.10:47821".into(),
                gpu_name: Some("RTX 4070".into()),
                vram_gb: 12.0,
                vram_free_gb: 11.0,
                shares_training: true,
                training_ready: true,
                paired: true,
                active_receiver: true,
            },
            crate::link::TrainingHost {
                key: "bb".into(),
                name: "Studio-5090".into(),
                addr: "192.168.1.20:47821".into(),
                gpu_name: Some("RTX 5090".into()),
                vram_gb: 32.0,
                vram_free_gb: 30.0,
                shares_training: true,
                training_ready: true,
                paired: true,
                active_receiver: false,
            },
            crate::link::TrainingHost {
                key: "cc".into(),
                name: "Workstation-4090".into(),
                addr: "192.168.1.30:47821".into(),
                gpu_name: Some("RTX 4090".into()),
                vram_gb: 24.0,
                vram_free_gb: 22.0,
                shares_training: true,
                training_ready: true,
                paired: true,
                active_receiver: false,
            },
        ];

        let ts = TrainSettings::default();
        match st.resolve_target(&ts, true) {
            ResolvedTarget::Remote(h) => {
                assert_eq!(h.name, "Studio-5090");
                assert!((h.vram_gb - 32.0).abs() < 0.01);
            }
            other => panic!("expected Studio-5090 (32 GB), got {other:?}"),
        }
    }

    /// The tab with something long in every place that takes text, in the
    /// state `mode` names.
    fn prepared(mode: &str) -> (crate::settings::Settings, TrainState) {
        let mut settings = crate::settings::Settings::default();
        // (Not on this disk: the background reading of it finds nothing.)
        settings.train.dataset_folder =
            "/no/such/folder/on/this/disk/but/a/long/path/all/the/same/to/my/training/pictures/of/mira/2026".into();
        settings.train.job.lora_name = "a_rather_long_name_for_a_lora_of_mine".into();
        let mut st = TrainState::new();
        // Nothing here may reach for the network, the GPU or the disk.
        st.scanned_once = true;
        st.last_hw_check = Some(Instant::now());
        st.local_gpu = LocalGpu {
            name: Some("NVIDIA GeForce RTX 4070 Ti SUPER".into()),
            vram_total_gb: if mode == "link" { 8.0 } else { 15.99 },
            vram_free_gb: 15.0,
            backend: gpu::GpuBackend::Cuda,
        };
        let there = |n: &str| Some(PathBuf::from(n));
        st.install = InstallStatus {
            base: BaseModel::Krea2,
            python: if mode == "setup" { None } else { there("python") },
            musubi_dir: there("musubi"),
            raw_dit: there("raw"),
            turbo_dit: None,
            turbo_lora: None,
            text_encoder: there("te"),
            vae: there("vae"),
        };
        // (Nor list this PC's own runs.)
        st.runs_started = true;
        let host = |name: &str, gpu: Option<&str>, vram: f32, paired: bool| crate::link::TrainingHost {
            key: name.into(),
            name: name.into(),
            addr: "192.168.1.20:47821".into(),
            gpu_name: gpu.map(str::to_string),
            vram_gb: vram,
            vram_free_gb: vram,
            shares_training: true,
            training_ready: paired,
            paired,
            active_receiver: false,
        };
        st.link_hosts = vec![
            host(
                "Workstation-In-The-Basement-With-A-Long-Name-And-Then-Some-More-Of-It",
                Some("NVIDIA RTX 6000 Ada Generation"),
                47.99,
                true,
            ),
            host("Studio-PC", Some("NVIDIA GeForce RTX 5090"), 31.84, true),
            host("Laptop", None, 0.0, false),
        ];
        // Runs kept on disk, with long names, one of them training now.
        let run = |name: &str, status: RunStatus, busy: bool, remote: bool| RunInfo {
            dir: PathBuf::from(format!("/models/training/runs/{name}_20261205_141500")),
            name: name.into(),
            manifest: None,
            status,
            busy,
            when: "2026-12-05 14:15".into(),
            modified: std::time::SystemTime::UNIX_EPOCH,
            remote,
            last_step: 1250,
            total_steps: 2500,
            checkpoints: vec![],
            preview_count: 12,
        };
        st.runs = vec![
            run("a_rather_long_name_for_a_lora_of_mine_and_then_some_more_of_it", RunStatus::Failed, false, true),
            run("mira", RunStatus::Finished, false, false),
            run("style", RunStatus::Running, true, false),
        ];
        st.history_note = Some("Couldn't delete the run: the process cannot access the file because it is being used by another process.".into());
        match mode {
            "link" => {
                settings.train.compute_mode = ComputeMode::SpecificLink;
                settings.train.preferred_host_key = "Studio-PC".into();
            }
            "advanced" => st.advanced_open = true,
            "zimage" => {
                settings.train.job.base = BaseModel::ZImage;
                st.install_base = BaseModel::ZImage;
                st.install.base = BaseModel::ZImage;
                st.install.text_encoder = None;
                st.advanced_open = true;
            }
            "captions" => {
                st.dataset_source = settings.train.source();
                st.dataset_scanned_at = Some(Instant::now());
                let mut scan = DatasetScan::default();
                (scan.image_count, scan.captioned_count, scan.readable) = (40, 40, true);
                (scan.small_count, scan.converted_count, scan.duplicate_count) = (3, 2, 1);
                st.dataset_scan = Some(scan);
                st.caption = Some(CaptionJob {
                    images: vec![PathBuf::from("a.png"); 40],
                    next: 7,
                    current: None,
                    written: 6,
                    failed: 0,
                    failed_in_a_row: 0,
                    last_error: String::new(),
                    brief: String::new(),
                });
                st.caption_note = Some(Err("Qwen3-VL 30B Thinking isn't downloaded yet — get it in Settings → AI Model.".into()));
            }
            "setup" => {
                st.setup_running = true;
                st.setup_stage = "Downloading Krea 2 RAW base model — 12.3 / 26.3 GB (47%)".into();
                st.setup_error = Some("Couldn't download Krea 2 RAW: connection lost at 13204377600 of 28240000000 bytes".into());
            }
            "running" | "done" => {
                st.running = mode == "running";
                st.running_on = format!("Workstation-In-The-Basement via Link ({})", st.link_hosts[0].gpu_label());
                st.stage = "[Workstation-In-The-Basement] Generating live preview (step 1250)…".into();
                st.total_steps = 2500;
                st.step = 1250;
                st.secs_per_step = Some(12.9);
                st.losses = (0..1250).step_by(10).map(|s| (s, 0.14 - s as f32 / 30_000.0)).collect();
                for step in (0..=1250).step_by(125) {
                    for role in [PromptRole::Subject, PromptRole::NewScene, PromptRole::Control] {
                        let metrics = PreviewMetrics { delta_vs_baseline: (step > 0).then_some(0.2), ..Default::default() };
                        st.previews.push(PreviewSnapshot { step, role, path: PathBuf::from(format!("{step}_{role:?}.png")), metrics });
                    }
                }
                // What it saved along the way, and what is known of the run.
                st.shown = Some(ShownRun {
                    job: Krea2JobConfig { steps: 2500, ..settings.train.job.clone() },
                    dataset: DatasetSource::flat(Path::new("/pictures/mira")),
                    remote: true,
                });
                for step in (125..=1250).step_by(125) {
                    let path = PathBuf::from(format!("/models/training/remote_runs/mine_20261205_141500/ckpt_{step:06}.safetensors"));
                    st.checkpoints.push(Checkpoint { step, path, is_final: false });
                }
                st.checkpoint_note = Some(Ok("Saved as a_rather_long_name_for_a_lora_of_mine_step1250.safetensors — in Generate's LoRA list.".into()));
                st.recompute_health();
                st.error = Some("Krea 2 trainer exited with an error: torch.OutOfMemoryError: CUDA out of memory. Checkpoints saved before that are in /models/training/runs/a_rather_long_name_for_a_lora_of_mine_20261205_141500/output.".into());
                st.logs = vec!["a_very_long_log_line_without_any_space_in_it_".repeat(6)];
                st.logs_open = true;
                if mode == "done" {
                    st.last_outcome = Some(RunOutcome {
                        final_lora: there("/models/training/runs/a_rather_long_name_for_a_lora_of_mine_20261205_141500/output/a_rather_long_name_for_a_lora_of_mine.safetensors"),
                        final_step: 2500,
                        installed_to_comfy: there("/models/comfyui/ComfyUI/models/loras/a_rather_long_name_for_a_lora_of_mine_2.safetensors"),
                        output_dir: there("/models/training/runs/a_rather_long_name_for_a_lora_of_mine_20261205_141500/output"),
                        ran_on: st.running_on.clone(),
                    });
                }
            }
            _ => {}
        }
        (settings, st)
    }

    /// Nothing in the tab is wider than the room the Settings window gives
    /// it. (Two four-way controls were, by a few points: their cards grew
    /// past the window's edge, which cut off each card's right border and
    /// every pill and button aligned to it. A long GPU name beside the Stop
    /// button, and a PC's name beside its Use button, did the same.)
    #[test]
    fn the_tab_keeps_to_the_width_of_the_settings_window() {
        use crate::slider::rig::Rig;
        struct Tab {
            settings: crate::settings::Settings,
            train: TrainState,
            used: egui::Rect,
            /// The app's fonts are in (the tab draws in the bold one).
            fonts: bool,
        }
        /// What the 530-point Settings window leaves a tab beside its
        /// 136-point sidebar and the 16-point gap after it.
        const WIDTH: f32 = 378.0;
        fn scene(ui: &mut egui::Ui, s: &mut Tab) {
            if !s.fonts {
                return;
            }
            crate::settings::begin_main_look();
            let column = egui::Rect::from_min_size(egui::pos2(8.0, 8.0), egui::vec2(WIDTH, 6000.0));
            ui.scope_builder(egui::UiBuilder::new().max_rect(column), |ui| {
                let folder = PathBuf::from("/a/folder/that/is/open/in/the/app/with/quite/a/long/path/to/it");
                settings_tab(ui, &mut s.settings, &mut s.train, Some(&folder));
                s.used = ui.min_rect();
            });
            crate::settings::end_main_look();
        }
        for mode in ["idle", "link", "advanced", "zimage", "captions", "setup", "running", "done"] {
            let (settings, train) = prepared(mode);
            let mut rig = Rig::new(Tab { settings, train, used: egui::Rect::NOTHING, fonts: false }, scene);
            crate::install_fallback_fonts(&rig.ctx);
            rig.state.fonts = true;
            // A screen tall enough for the whole tab to be drawn (what is
            // off-screen is laid out but not painted).
            rig.screen = egui::vec2(640.0, 6000.0);
            // A few frames: a row learns its own height from the frame before.
            for _ in 0..4 {
                rig.frame(vec![]);
            }
            let used = rig.state.used;
            assert!(used.height() > 400.0, "{mode}: the tab drew ({} tall)", used.height());
            assert!(used.width() <= WIDTH + 0.5, "{mode}: the tab is {} wide in a column of {WIDTH}", used.width());
            assert!(used.left() >= 7.5, "{mode}: the tab starts at {}", used.left());

            // And a row's controls don't run back over its label.
            let right_of = |text: &str| rig.texts(text).iter().map(|r| r.right()).fold(f32::MIN, f32::max);
            let left_of = |text: &str| rig.texts(text).iter().map(|r| r.left()).fold(f32::MAX, f32::min);
            assert_eq!((rig.texts("Training images").len(), rig.texts("Browse…").len()), (1, 1), "{mode}");
            assert!(right_of("Training images") < left_of("Browse…"), "{mode}: the folder buttons are over their label");
            if mode == "advanced" {
                assert_eq!(rig.texts("32").len(), 2, "rank and alpha");
                assert!(right_of("LoRA rank / alpha") < left_of("32"), "the rank and alpha boxes are over their label");
                // Every prompt has a box of its own, and no checkpoint interval reads as "Auto".
                for label in ["Subject preview prompt", "New scene preview prompt", "Control preview prompt"] {
                    assert_eq!(rig.texts(label).len(), 1, "{label}");
                }
                assert_eq!(rig.texts("Auto").len(), 3, "where it runs, the checkpoint interval and the optimizer");
                assert_eq!(rig.texts("Anti-crunch Krea 2 Turbo lock").len(), 1);
            }
            if mode == "zimage" {
                // Nothing of Krea 2's own is offered for another model.
                assert_eq!(rig.texts("Anti-crunch Krea 2 Turbo lock").len(), 0);
                assert_eq!(rig.texts("Turbo previews").len(), 0);
                assert_eq!(rig.texts("Set up Z-Image").len(), 1);
            }
            if mode == "captions" {
                assert_eq!(rig.texts("Writing captions").len(), 1);
                assert_eq!(rig.texts("Image 7 of 40 · starting…").len(), 1);
            }
            // The runs on disk: one that is training now can't be opened or deleted.
            assert_eq!((rig.texts("Open").len(), rig.texts("Delete").len()), (2, 2), "{mode}");
            assert!(right_of("mira · 2026-12-05 14:15") < left_of("Open"), "{mode}: a run's name runs under its buttons");
            if mode == "done" {
                // Any checkpoint can be saved, and the run carried on from one.
                assert_eq!(rig.texts("Save as LoRA").len(), 1);
                assert_eq!(rig.texts("Continue from step 1250").len(), 1);
            }
            if mode == "running" {
                assert_eq!(rig.texts("Save as LoRA").len(), 1);
                assert_eq!(rig.texts("Continue from step 1250").len(), 0, "not while it is still training");
            }
            if mode == "link" {
                // Each PC's name stops short of its Use button.
                let name = "Workstation-In-The-Basement-With-A-Long-Name-And-Then-Some-More-Of-It";
                assert_eq!(rig.texts("Use").len(), 1, "one PC can be picked besides the picked one");
                assert_eq!(rig.texts(name).len(), 1);
                assert!(right_of(name) < left_of("Use"), "the long name runs under its Use button");
                assert!(left_of("Use") < used.right() && left_of("Use") > used.center().x, "Use is on the right");
            }
        }
    }

    /// A run of `steps` steps on screen that saved checkpoints at 250 and 500.
    fn showing_a_run(steps: u32) -> TrainState {
        let mut st = TrainState::new();
        st.runs_started = true;
        let job = Krea2JobConfig { lora_name: "mira".into(), steps, ..Default::default() };
        st.shown = Some(ShownRun { job, dataset: DatasetSource::flat(Path::new("/pictures/mira")), remote: false });
        for step in [250, 500] {
            let path = PathBuf::from(format!("/runs/mira_20261219_100000/output/mira-step{step:08}.safetensors"));
            st.checkpoints.push(Checkpoint { step, path, is_final: false });
        }
        st
    }

    #[test]
    fn a_stopped_run_carries_on_from_the_checkpoint_picked() {
        let mut st = showing_a_run(1000);
        // The latest, unless another is picked.
        let plan = st.carry_on_plan().expect("half of it is left");
        assert_eq!((plan.from.step, plan.job.step_offset, plan.job.steps, plan.extends), (500, 500, 500, false));
        assert_eq!(plan.job.end_step(), 1000);
        // Further down the schedule than a fresh run starts.
        assert!(plan.job.learning_rate < st.shown.as_ref().unwrap().job.learning_rate);
        st.checkpoint_pick = Some(st.checkpoints[0].path.clone());
        let plan = st.carry_on_plan().unwrap();
        assert_eq!((plan.from.step, plan.job.step_offset, plan.job.steps), (250, 250, 750));
        // A pick that is no longer in the list falls back to the latest.
        st.checkpoint_pick = Some(PathBuf::from("/gone.safetensors"));
        assert_eq!(st.picked_checkpoint().map(|c| c.step), Some(500));
    }

    #[test]
    fn a_finished_run_can_be_trained_further() {
        let mut st = showing_a_run(500);
        st.checkpoints.push(Checkpoint { step: 500, path: PathBuf::from("/runs/mira_20261219_100000/output/mira.safetensors"), is_final: true });
        let plan = st.carry_on_plan().expect("a finished run can go on");
        assert!(plan.extends);
        assert_eq!((plan.job.step_offset, plan.job.steps, plan.job.end_step()), (500, EXTRA_STEPS, 500 + EXTRA_STEPS));
        // Gently, by the rate the run started at.
        let started_at = st.shown.as_ref().unwrap().job.learning_rate;
        assert!((plan.job.learning_rate - started_at * 0.3).abs() < 1e-9);
        // The run that came of it, finished in its turn, goes on at the same
        // rate — not three tenths of three tenths.
        let again = plan.job.extended(plan.job.end_step(), EXTRA_STEPS);
        assert_eq!(again.learning_rate, plan.job.learning_rate);
        // From the trainer's own file for that step, where there is one.
        assert!(!plan.from.is_final);
        // Not from somewhere in the middle of nowhere: a checkpoint with too
        // little of the run left isn't "finished" either.
        st.shown.as_mut().unwrap().job.steps = 520;
        assert!(st.carry_on_plan().is_some_and(|p| p.extends), "20 steps short of the end counts as the end");

        // A run from before runs kept their settings can't be carried on.
        st.shown.as_mut().unwrap().job.steps = 0;
        assert!(st.carry_on_plan().is_none());
    }

    #[test]
    fn a_link_hosts_finished_z_image_lora_is_not_fed_back_to_the_trainer() {
        let mut st = showing_a_run(500);
        let shown = st.shown.as_mut().unwrap();
        shown.remote = true;
        shown.job.base = BaseModel::ZImage;
        // Only the LoRA as the host converted it for ComfyUI came back.
        st.checkpoints = vec![Checkpoint { step: 500, path: PathBuf::from("/remote_runs/mira_x/mira.safetensors"), is_final: true }];
        assert!(st.carry_on_plan().is_none());
        // Krea 2's is the trainer's own file, and can be.
        st.shown.as_mut().unwrap().job.base = BaseModel::Krea2;
        assert!(st.carry_on_plan().is_some());
    }

    #[test]
    fn the_end_of_a_run_lists_its_lora_and_tells_the_user() {
        let mut st = showing_a_run(1000);
        st.running = true;
        let lora = PathBuf::from("/runs/mira_20261219_100000/output/mira.safetensors");
        let outcome = RunOutcome {
            final_lora: Some(lora.clone()),
            final_step: 1000,
            installed_to_comfy: Some(PathBuf::from("/loras/mira.safetensors")),
            output_dir: None,
            ran_on: "This PC".into(),
        };
        st.tx.send(WorkerMsg::RunDone(Ok(outcome))).unwrap();
        st.tick(&egui::Context::default());
        assert!(!st.running && !st.holds_close());
        assert_eq!(st.checkpoints.last(), Some(&Checkpoint { step: 1000, path: lora, is_final: true }));
        assert_eq!(st.notice.take().as_deref(), Some("Training finished — mira is ready in Generate"));

        // A failure is told too; a Stop the user clicked is not an error.
        st.running = true;
        st.tx.send(WorkerMsg::RunDone(Err("CUDA out of memory".into()))).unwrap();
        st.tick(&egui::Context::default());
        assert_eq!(st.error.as_deref(), Some("CUDA out of memory"));
        assert!(st.notice.take().is_some_and(|n| n.contains("error")));
        st.running = true;
        st.run_cancel.store(true, Ordering::SeqCst);
        st.tx.send(WorkerMsg::RunDone(Err(krea2::STOPPED.into()))).unwrap();
        st.tick(&egui::Context::default());
        assert_eq!((st.error.as_deref(), st.notice.take()), (None, None));
    }

    #[test]
    fn a_picture_of_a_run_no_longer_on_screen_is_dropped() {
        let mut st = showing_a_run(1000);
        let preview = |epoch: u64, step: u32| WorkerMsg::RunPreview {
            epoch,
            step,
            role: PromptRole::Subject,
            path: PathBuf::from(format!("{step}.png")),
            metrics: PreviewMetrics::default(),
            stamp: BaselineStamp { rgb: Vec::new() },
        };
        st.tx.send(preview(st.view_epoch, 250)).unwrap();
        st.tx.send(preview(st.view_epoch + 1, 500)).unwrap();
        st.tick(&egui::Context::default());
        assert_eq!(st.previews.iter().map(|p| p.step).collect::<Vec<_>>(), [250]);
        // Putting another run on screen forgets this one's.
        st.clear_view();
        assert!(st.previews.is_empty() && st.checkpoints.is_empty() && st.shown.is_none());
    }

    #[test]
    fn closing_the_app_is_held_only_while_something_runs() {
        let mut st = TrainState::new();
        assert!(!st.holds_close());
        st.running = true;
        assert!(st.holds_close());
        // Once the user has said to stop and close, the next request goes through.
        st.close_confirmed = true;
        assert!(!st.holds_close());
    }

    #[test]
    fn a_caption_is_saved_as_one_plain_line() {
        assert_eq!(tidy_caption("  \"sks sitting on a bench,\n  in the rain.\"  "), "sks sitting on a bench, in the rain.");
        assert_eq!(tidy_caption("**Caption:** A red barn at dusk."), "A red barn at dusk.");
        assert_eq!(tidy_caption("Caption: “A red barn.”"), "A red barn.");
        assert_eq!(tidy_caption(" \n "), "");
        assert_eq!(tidy_caption(&"word ".repeat(1000)).chars().count(), 1200);
    }

    #[test]
    fn the_caption_brief_names_the_subject_but_never_a_style() {
        let mut job = Krea2JobConfig { trigger_word: "ohwx".into(), ..Default::default() };
        assert!(caption_brief(&job).contains("Call the main subject \"ohwx\""));
        // A style LoRA's captions say what is shown, and the trigger word
        // (added when the images are staged) stands for the look.
        job.preset = TrainPreset::Style;
        let brief = caption_brief(&job);
        assert!(!brief.contains("ohwx") && brief.contains("leave the style itself"));
        job.preset = TrainPreset::Character;
        job.trigger_word = "  ".into();
        assert!(!caption_brief(&job).contains("Call the main subject"));
    }

    #[test]
    fn a_link_hosts_files_are_kept_under_this_pcs_names() {
        let dir = std::env::temp_dir().join(format!("clarity_train_blob_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let arrived = dir.join(".link-1-2-0.part");
        std::fs::write(&arrived, b"new").unwrap();
        let dst = dir.join("ckpt_000250.safetensors");
        // One already there under that name (sent twice) is replaced.
        std::fs::write(&dst, b"old").unwrap();
        assert_eq!(keep_blob(&arrived, &dst), Some(dst.clone()));
        assert_eq!(std::fs::read(&dst).unwrap(), b"new");
        assert!(!arrived.exists());
        // Only names of the two kinds a host sends are taken as a step's file.
        assert_eq!(runs::remote_checkpoint_step("ckpt_000250.safetensors"), Some(250));
        assert_eq!(runs::remote_checkpoint_step("../ckpt_000250.safetensors"), None);
        assert_eq!(runs::remote_preview("preview_000250_1.png"), Some((250, PromptRole::NewScene)));
        assert_eq!(runs::remote_preview("preview_x_1.png"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Where nothing trains (a Mac) every mode is a Link PC's, and without one
    /// the reason says how to get it.
    #[test]
    fn a_computer_without_a_card_trains_on_a_link_pc() {
        crate::link::RUNS_HERE_FOR_TEST.set(Some(false));
        let mut st = TrainState::new();
        let host = |key: &str, vram_gb: f32| crate::link::TrainingHost {
            key: key.into(),
            name: format!("PC {key}"),
            addr: "192.168.1.20:47821".into(),
            gpu_name: Some("RTX".into()),
            vram_gb,
            vram_free_gb: vram_gb,
            shares_training: true,
            training_ready: true,
            paired: true,
            active_receiver: false,
        };
        let picked = |st: &TrainState, mode, key: &str| {
            let ts = TrainSettings { compute_mode: mode, preferred_host_key: key.into(), ..Default::default() };
            match st.resolve_target(&ts, true) {
                ResolvedTarget::Remote(h) => h.name,
                ResolvedTarget::Unavailable(why) => why,
                ResolvedTarget::Local(_) => "here".into(),
            }
        };
        assert!(picked(&st, ComputeMode::Auto, "").contains("Pair one in Settings → Link"));
        st.link_hosts = vec![host("small", 16.0), host("big", 32.0)];
        for mode in [ComputeMode::Auto, ComputeMode::MostVram, ComputeMode::LocalOnly] {
            assert_eq!(picked(&st, mode, "small"), "PC big");
        }
        assert_eq!(picked(&st, ComputeMode::SpecificLink, "small"), "PC small");
        let off = st.resolve_target(&TrainSettings::default(), false);
        assert!(matches!(off, ResolvedTarget::Unavailable(why) if why.contains("Turn on \"AI training\"")));
        crate::link::RUNS_HERE_FOR_TEST.set(None);
    }

    /// A Radeon built into the processor trains by itself, but a graphics card
    /// on a Link PC goes first, whichever has more memory; and it is never
    /// what a PC with a card of its own sends its training to.
    #[test]
    fn a_graphics_card_goes_before_shared_memory() {
        // (As on a PC, also where the tests run on a Mac.)
        crate::link::RUNS_HERE_FOR_TEST.set(Some(true));
        let radeon = "AMD Radeon(TM) 8060S Graphics";
        let host = |name: &str, gpu: &str, vram_gb: f32| crate::link::TrainingHost {
            key: name.into(),
            name: name.into(),
            addr: "192.168.1.20:47821".into(),
            gpu_name: Some(gpu.into()),
            vram_gb,
            vram_free_gb: vram_gb,
            shares_training: true,
            training_ready: true,
            paired: true,
            active_receiver: false,
        };
        let mut st = TrainState::new();
        let mut go = |here: (&str, f32, gpu::GpuBackend), hosts: Vec<crate::link::TrainingHost>, mode| {
            st.local_gpu =
                LocalGpu { name: Some(here.0.into()), vram_total_gb: here.1, vram_free_gb: here.1, backend: here.2 };
            st.link_hosts = hosts;
            match st.resolve_target(&TrainSettings { compute_mode: mode, ..Default::default() }, true) {
                ResolvedTarget::Local(_) => "here".to_string(),
                ResolvedTarget::Remote(h) => h.name,
                ResolvedTarget::Unavailable(why) => why,
            }
        };
        let shared = (radeon, 18.3, gpu::GpuBackend::Rocm);
        let card = ("NVIDIA GeForce RTX 5080 Laptop GPU", 15.9, gpu::GpuBackend::Cuda);
        let rtx = || host("rtx", "NVIDIA GeForce RTX 5080 Laptop GPU", 15.9);
        for mode in [ComputeMode::Auto, ComputeMode::MostVram] {
            assert_eq!(go(shared, vec![], mode), "here");
            assert_eq!(go(shared, vec![host("other", radeon, 18.0)], mode), "here");
            assert_eq!(go(shared, vec![host("big", radeon, 90.0), rtx()], mode), "rtx");
            assert_eq!(go(card, vec![host("big", radeon, 90.0)], mode), "here");
        }
        assert_eq!(go(shared, vec![host("big", radeon, 90.0)], ComputeMode::MostVram), "big");
        assert_eq!(go(shared, vec![rtx()], ComputeMode::LocalOnly), "here");
        let mut hosts = vec![host("big", radeon, 90.0), rtx()];
        crate::link::sort_training_hosts(&mut hosts);
        assert_eq!(hosts[0].name, "rtx");
        assert_eq!(hosts[1].gpu_label(), "Radeon(TM) 8060S Graphics · 90 GB shared memory");
    }

    #[test]
    fn most_vram_mode_picks_bigger_link_pc_even_when_local_can_train() {
        // (As on a PC, also where the tests run on a Mac.)
        crate::link::RUNS_HERE_FOR_TEST.set(Some(true));
        let mut st = TrainState::new();
        st.local_gpu = LocalGpu {
            name: Some("RTX 4070".into()),
            vram_total_gb: 12.0,
            vram_free_gb: 10.0,
            backend: gpu::GpuBackend::Cuda,
        };
        st.link_hosts = vec![crate::link::TrainingHost {
            key: "bb".into(),
            name: "Studio-5090".into(),
            addr: "192.168.1.20:47821".into(),
            gpu_name: Some("RTX 5090".into()),
            vram_gb: 32.0,
            vram_free_gb: 30.0,
            shares_training: true,
            training_ready: true,
            paired: true,
            active_receiver: false,
        }];
        let mut ts = TrainSettings::default();
        // Auto uses local since 12 GB >= MIN_KREA2_VRAM_GB.
        assert!(matches!(st.resolve_target(&ts, true), ResolvedTarget::Local(_)));
        // MostVram upgrades to the 32 GB Link PC!
        ts.compute_mode = ComputeMode::MostVram;
        match st.resolve_target(&ts, true) {
            ResolvedTarget::Remote(h) => assert_eq!(h.name, "Studio-5090"),
            other => panic!("expected Studio-5090, got {other:?}"),
        }
    }
}
