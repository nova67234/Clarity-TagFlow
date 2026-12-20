//! AI Training (Settings → AI Training): Krea 2 LoRA trainer with automatic
//! Link multi-PC VRAM routing and live visual quality previews.
//!
//! - **Krea 2 first**: trains on Krea 2 RAW (`musubi-tuner`, `krea2_shift`,
//!   anti-crunch boundary exclusion) so finished LoRAs render cleanly on
//!   Krea 2 Turbo in Clarity TagFlow's Generate tab.
//! - **Link auto-VRAM**: when this PC doesn't have enough VRAM (< 12 GB) — or
//!   when "Most VRAM" mode is selected — automatically probes paired Link PCs,
//!   picks whichever computer has the most VRAM, uploads the dataset over the
//!   encrypted Link session, streams live progress + preview PNGs back, and
//!   saves the finished LoRA locally into ComfyUI's `models/loras/`.
//! - **Live preview & health verdict**: displays Step 0 (baseline) vs. live
//!   checkpoints side-by-side with automated quality/overfitting checks so you
//!   can tell at a glance if training is turning out great or needs adjustment.

pub(crate) mod gpu;
pub(crate) mod health;
pub(crate) mod krea2;

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use eframe::egui;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::theme::{EDGE, MUTED, PANEL, TEXT};
use gpu::{LocalGpu, MIN_KREA2_VRAM_LABEL};
use health::{BaselineStamp, HealthGrade, HealthReport, PreviewMetrics, PromptRole};
use krea2::{DatasetScan, EngineEvent, InstallStatus, Krea2JobConfig, RunFor, TrainPreset};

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
    pub compute_mode: ComputeMode,
    /// Hex identity key of the Link host picked in `ComputeMode::SpecificLink`.
    pub preferred_host_key: String,
    pub job: Krea2JobConfig,
}

impl Default for TrainSettings {
    fn default() -> Self {
        Self {
            dataset_folder: String::new(),
            compute_mode: ComputeMode::Auto,
            preferred_host_key: String::new(),
            job: Krea2JobConfig::default(),
        }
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
        folder: String,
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
        step: u32,
        role: PromptRole,
        path: PathBuf,
        metrics: PreviewMetrics,
        stamp: BaselineStamp,
    },
    RunCheckpoint {
        step: u32,
        path: PathBuf,
    },
    RunDone(Result<RunOutcome, String>),
}

#[derive(Clone, Debug)]
struct RunOutcome {
    final_lora: Option<PathBuf>,
    installed_to_comfy: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    ran_on: String,
}

/// Live runtime state for AI Training (owned by `ViewerApp`, ticked every frame).
pub struct TrainState {
    local_gpu: LocalGpu,
    install: InstallStatus,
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
    dataset_folder: String,
    dataset_scan: Option<DatasetScan>,
    dataset_scanning: bool,
    dataset_scanned_at: Option<Instant>,
    dataset_warning: Option<(String, Option<String>)>,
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
    /// Saved checkpoints & final installed LoRA.
    checkpoints: Vec<(u32, PathBuf)>,
    last_outcome: Option<RunOutcome>,
    error: Option<String>,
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
            last_hw_check: None,
            install_read: false,
            link_hosts: Vec::new(),
            scanning_links: false,
            scanned_once: false,
            dataset_folder: String::new(),
            dataset_scan: None,
            dataset_scanning: false,
            dataset_scanned_at: None,
            dataset_warning: None,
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
            checkpoints: Vec::new(),
            last_outcome: None,
            error: None,
            tx,
            rx,
        }
    }

    /// Whether the comparison window is up (it takes Escape before Settings does).
    pub(crate) fn comparing(&self) -> bool {
        self.lightbox_open && !self.previews.is_empty()
    }

    /// Sidebar status dot for Settings → AI Training (no icons — matches Updates).
    pub(crate) fn tab_dot(&self) -> crate::settings::TabDot {
        if self.error.is_some()
            || self.setup_error.is_some()
            || (self.running && self.health.grade == HealthGrade::NeedsAttention)
        {
            crate::settings::TabDot::Alert
        } else if self.running || self.setup_running {
            crate::settings::TabDot::Active
        } else {
            crate::settings::TabDot::None
        }
    }

    /// Drain worker events every frame so training & live previews stay updated
    /// even when the Settings window is closed and reopened.
    pub fn tick(&mut self, ctx: &egui::Context) {
        let mut changed = false;
        while let Ok(msg) = self.rx.try_recv() {
            changed = true;
            match msg {
                WorkerMsg::ScanDone(hosts) => {
                    self.link_hosts = hosts;
                    self.scanning_links = false;
                }
                WorkerMsg::DatasetScanned { folder, scan } => {
                    self.dataset_scanning = false;
                    // A reading of a folder that has since been changed is
                    // dropped; the new folder gets its own.
                    if folder == self.dataset_folder {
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
                    self.install = krea2::inspect_install();
                    match res {
                        Ok(()) => {
                            self.setup_error = None;
                            self.setup_stage = "Krea 2 trainer is ready".into();
                        }
                        // Cancel is the user's own doing, not an error to report.
                        Err(_) if self.setup_cancel.load(Ordering::SeqCst) => {
                            self.setup_error = None;
                            self.setup_stage = "Setup cancelled — downloads resume where they stopped".into();
                        }
                        Err(e) => {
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
                WorkerMsg::RunPreview { step, role, path, metrics, stamp } => {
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
                WorkerMsg::RunCheckpoint { step, path } => {
                    if !self.checkpoints.iter().any(|(_, p)| p == &path) {
                        self.checkpoints.push((step, path));
                    }
                }
                WorkerMsg::RunDone(res) => {
                    self.running = false;
                    match res {
                        Ok(outcome) => {
                            self.error = None;
                            self.stage = if outcome.installed_to_comfy.is_some() {
                                "Finished — LoRA saved to Krea 2 LoRAs".into()
                            } else {
                                "Finished".into()
                            };
                            self.last_outcome = Some(outcome);
                            self.recompute_health();
                        }
                        // Stop is the user's own doing, not an error to report.
                        Err(_) if self.run_cancel.load(Ordering::SeqCst) => {
                            self.error = None;
                            self.stage = "Stopped".into();
                        }
                        Err(e) => {
                            self.error = Some(e);
                            self.stage = "Stopped".into();
                        }
                    }
                }
            }
        }
        if changed || self.running || self.setup_running || self.scanning_links {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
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
            &self.losses,
            self.baseline_metrics[0].as_ref(),
            self.latest_metrics[0].as_ref(),
            self.latest_metrics[2].as_ref(),
        );
    }

    fn refresh_hw_if_needed(&mut self, ctx: &egui::Context) {
        if self.last_hw_check.is_none_or(|t| t.elapsed() > Duration::from_secs(10)) {
            // The first GPU reading is taken on a background thread. Until it
            // is in, this one is empty ("0 GB VRAM"): keep asking, a few times
            // a second, instead of showing that for the next 10 seconds (and
            // then until something else made the window redraw).
            let probed = gpu::local_gpu_probed();
            self.local_gpu = gpu::cached_local_gpu();
            if probed {
                self.install = krea2::inspect_install();
                self.last_hw_check = Some(Instant::now());
            } else {
                if !self.install_read {
                    self.install = krea2::inspect_install();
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

    /// Keep [`Self::dataset_scan`] current for `folder` without reading the
    /// disk on the UI thread: a reading is started when the folder changes,
    /// and again every 10 seconds while the tab is showing.
    fn refresh_dataset_scan(&mut self, folder: &str, ctx: &egui::Context) {
        let folder = folder.trim();
        if folder.is_empty() {
            self.dataset_folder.clear();
            self.dataset_scan = None;
            self.dataset_warning = None;
            return;
        }
        let changed = self.dataset_folder != folder;
        if changed {
            // Never the last folder's numbers under the new folder's name.
            self.dataset_folder = folder.to_string();
            self.dataset_scan = None;
            self.dataset_warning = None;
        }
        let stale = self.dataset_scanned_at.is_none_or(|t| t.elapsed() > Duration::from_secs(10));
        if self.dataset_scanning || !(changed || (stale && !self.running)) {
            return;
        }
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();
        let folder = folder.to_string();
        self.dataset_scanning = std::thread::Builder::new()
            .name("train-dataset-scan".into())
            .spawn(move || {
                let scan = krea2::scan_dataset(Path::new(&folder));
                let _ = tx.send(WorkerMsg::DatasetScanned { folder, scan });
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
        match ts.compute_mode {
            ComputeMode::Auto => {
                if self.local_gpu.can_train_krea2() {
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
                if let Some(host) = best_link
                    && host.vram_gb > local_v + 0.5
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

    fn start_local_setup(&mut self, ctx: &egui::Context) {
        if self.setup_running || self.running {
            return;
        }
        self.setup_running = true;
        self.setup_error = None;
        self.setup_stage = "Starting Krea 2 trainer setup…".into();
        let cancel = Arc::new(AtomicBool::new(false));
        self.setup_cancel = cancel.clone();
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();

        let started = std::thread::Builder::new().name("krea2-train-setup".into()).spawn(move || {
            let res = krea2::run_setup(&cancel, &mut |ev| {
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

    fn start_training(&mut self, ts: &TrainSettings, target: ResolvedTarget, ctx: &egui::Context) {
        if self.running || self.setup_running {
            return;
        }
        let folder = PathBuf::from(ts.dataset_folder.trim());
        if !folder.is_dir() {
            self.error = Some("Choose a training image folder first.".into());
            return;
        }
        let job = ts.job.clone();
        self.running = true;
        self.error = None;
        self.last_outcome = None;
        self.step = 0;
        self.total_steps = job.steps;
        self.secs_per_step = None;
        self.losses.clear();
        self.logs.clear();
        self.previews.clear();
        self.baseline_stamps = [None, None, None];
        self.baseline_metrics = [None, None, None];
        self.latest_metrics = [None, None, None];
        self.checkpoints.clear();
        // The last run's pictures (and their textures) go with it.
        self.textures.clear();
        self.selected_step = None;
        self.health = HealthReport {
            grade: HealthGrade::WarmingUp,
            summary: "Preparing dataset and caching latents…".into(),
            advice: "Live previews appear automatically starting at Step 0 (baseline).".into(),
            ..Default::default()
        };

        let cancel = Arc::new(AtomicBool::new(false));
        self.run_cancel = cancel.clone();
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();

        let started = match target {
            ResolvedTarget::Local(gpu_info) => {
                self.running_on = format!("This PC ({})", gpu_info.label());
                self.stage = "Starting local Krea 2 training…".into();
                std::thread::Builder::new().name("krea2-train-local".into()).spawn(move || {
                    let mut base_stamps: [Option<BaselineStamp>; 3] = [None, None, None];
                    let res = krea2::run_training(&folder, &job, &gpu_info, RunFor::ThisPc, &cancel, &mut |ev| {
                        forward_engine_event(ev, &mut base_stamps, &tx, &ctx_c);
                    })
                    .map(|r| RunOutcome {
                        final_lora: r.final_lora,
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
                    let res = run_remote_training(&folder, &job, &host, &cancel, &tx, &ctx_c);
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

fn forward_engine_event(
    ev: EngineEvent,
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
        EngineEvent::Preview { step, role, path } => {
            if let Ok(img) = image::open(&path) {
                let idx = role_index(role);
                let base = if step == 0 { None } else { base_stamps[idx].as_ref() };
                let (metrics, stamp) = health::analyze_preview(&img, base);
                if step == 0 {
                    base_stamps[idx] = Some(stamp.clone());
                }
                let _ = tx.send(WorkerMsg::RunPreview { step, role, path, metrics, stamp });
            }
        }
        EngineEvent::Checkpoint { step, path } => {
            let _ = tx.send(WorkerMsg::RunCheckpoint { step, path });
        }
    }
    ctx.request_repaint();
}

// ---------------------------------------------------------------------------
// Link remote training: client dispatcher & host RPC handler (`train.run`)
// ---------------------------------------------------------------------------

/// Pack `dataset_dir`'s images and `.txt` captions into an uncompressed zip
/// (PNG/JPG/WebP are already compressed, so Stored is instant).
fn pack_dataset_zip(dataset_dir: &Path, zip_path: &Path) -> Result<usize, String> {
    if let Some(p) = zip_path.parent() {
        std::fs::create_dir_all(p).map_err(|e| format!("create zip dir: {e}"))?;
    }
    let file = std::fs::File::create(zip_path).map_err(|e| format!("create dataset zip: {e}"))?;
    let mut zw = zip::ZipWriter::new(file);
    let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);

    let mut files: Vec<PathBuf> = std::fs::read_dir(dataset_dir)
        .map_err(|e| format!("read dataset folder: {e}"))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| krea2::is_train_image(p))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err("No images found in the selected training folder.".into());
    }
    // Say so here, before a long upload the host would only turn away.
    let size_of = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let total: u64 = files.iter().map(|p| size_of(p) + size_of(&p.with_extension("txt"))).sum();
    // (The archive adds a little per file on top of the files themselves.)
    let room = krea2::DATASET_MAX_BYTES.saturating_sub(files.len() as u64 * 512);
    if total > room || files.len() * 2 > krea2::DATASET_MAX_FILES {
        return Err(format!(
            "This folder is too big to send over Link ({} images, {:.1} GB — up to {} images and 2 GB). Train on fewer or smaller images.",
            files.len(),
            total as f64 / (1u64 << 30) as f64,
            krea2::DATASET_MAX_FILES / 2
        ));
    }

    for (idx, img_path) in files.iter().enumerate() {
        let ext = img_path.extension().and_then(|e| e.to_str()).unwrap_or("png").to_ascii_lowercase();
        let stem = format!("img_{idx:04}");
        let mut img = std::fs::File::open(img_path).map_err(|e| format!("read {}: {e}", img_path.display()))?;
        zw.start_file(format!("{stem}.{ext}"), opts).map_err(|e| e.to_string())?;
        std::io::copy(&mut img, &mut zw).map_err(|e| format!("read {}: {e}", img_path.display()))?;

        let txt = img_path.with_extension("txt");
        if let Ok(cap) = std::fs::read(&txt) {
            zw.start_file(format!("{stem}.txt"), opts).map_err(|e| e.to_string())?;
            zw.write_all(&cap).map_err(|e| e.to_string())?;
        }
    }
    zw.finish().map_err(|e| e.to_string())?;
    Ok(files.len())
}

fn run_remote_training(
    dataset_dir: &Path,
    job: &Krea2JobConfig,
    host: &crate::link::TrainingHost,
    cancel: &Arc<AtomicBool>,
    tx: &mpsc::Sender<WorkerMsg>,
    ctx: &egui::Context,
) -> Result<RunOutcome, String> {
    let stage = |s: String| {
        let _ = tx.send(WorkerMsg::RunStage(s));
        ctx.request_repaint();
    };
    stage(format!("Packing dataset for {}…", host.name));
    let work = crate::link::job_dir("train-send");
    // The packed copy of the images goes when this function returns, however it returns.
    let work_c = work.clone();
    let _remove_work = OnDrop(move || {
        let _ = std::fs::remove_dir_all(&work_c);
    });
    let zip_path = work.join("dataset.zip");
    let count = pack_dataset_zip(dataset_dir, &zip_path)?;
    let _ = tx.send(WorkerMsg::RunLog(format!(
        "Uploading {count} images to {} ({}) over encrypted Link…",
        host.name,
        host.gpu_label()
    )));
    ctx.request_repaint();

    let (peer, owned_peer) = crate::link::connect_training_peer(host)?;
    // A session opened just for this job is closed on every way out too.
    let peer_c = peer.clone();
    let _close_peer = OnDrop(move || {
        if owned_peer {
            peer_c.close();
        }
    });
    let body = json!({
        "model": "krea2",
        "job": job,
    });
    // What comes back (previews and the LoRA) is kept like a local run's
    // output: the newest few.
    let received = krea2::training_root().join("remote_runs");
    krea2::prune_runs(&received, krea2::KEEP_RUNS.saturating_sub(1), &mut |ev| {
        if let EngineEvent::Log(l) = ev {
            let _ = tx.send(WorkerMsg::RunLog(l));
        }
    });
    let recv_dir = received.join(format!("{}_{}", job.clean_name(), chrono::Local::now().format("%Y%m%d_%H%M%S")));
    std::fs::create_dir_all(&recv_dir).map_err(|e| format!("create local output dir: {e}"))?;

    stage(format!("Uploading dataset to {}…", host.name));
    let mut call = peer.call(
        "train.run",
        body,
        vec![crate::link::BlobSrc::File { name: "dataset.zip".into(), path: zip_path.clone() }],
        &recv_dir,
    )?;

    let mut base_stamps: [Option<BaselineStamp>; 3] = [None, None, None];
    let mut final_lora: Option<PathBuf> = None;
    let mut installed: Option<PathBuf> = None;
    let clean_name = job.clean_name();

    let res = crate::link::finish_call(&mut call, &|| cancel.load(Ordering::SeqCst), &mut |ev| match ev {
        crate::link::CallEvent::Event(v) => {
            if let Some(kind) = v.get("kind").and_then(Value::as_str) {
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
                        let total = v.get("total").and_then(Value::as_u64).unwrap_or(job.steps as u64) as u32;
                        let loss = v.get("loss").and_then(Value::as_f64).map(|x| x as f32);
                        let spd = v.get("secs_per_step").and_then(Value::as_f64).map(|x| x as f32);
                        let _ = tx.send(WorkerMsg::RunProgress {
                            step,
                            total_steps: total,
                            loss,
                            secs_per_step: spd,
                        });
                    }
                    _ => {}
                }
                ctx.request_repaint();
            }
        }
        crate::link::CallEvent::Blob { name, path } => {
            if let Some(rest) = name.strip_prefix("preview_") {
                // `preview_000250_0.png`
                let stem = rest.trim_end_matches(".png");
                let mut parts = stem.split('_');
                let step = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                let r_idx = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
                let role = PromptRole::from_index(r_idx);
                let r_idx = r_idx.min(2);
                if let Ok(img) = image::open(&path) {
                    let base = if step == 0 { None } else { base_stamps[r_idx.min(2)].as_ref() };
                    let (metrics, stamp) = health::analyze_preview(&img, base);
                    if step == 0 {
                        base_stamps[r_idx.min(2)] = Some(stamp.clone());
                    }
                    let _ = tx.send(WorkerMsg::RunPreview { step, role, path, metrics, stamp });
                    ctx.request_repaint();
                }
            } else if name.ends_with(".safetensors") {
                if let Ok(dst) = krea2::install_lora_to_comfy(&path, &clean_name) {
                    installed = Some(dst);
                }
                final_lora = Some(path.clone());
                let _ = tx.send(WorkerMsg::RunCheckpoint { step: job.steps, path });
                ctx.request_repaint();
            }
        }
        _ => {}
    });

    res?;
    Ok(RunOutcome {
        final_lora,
        installed_to_comfy: installed,
        output_dir: Some(recv_dir),
        ran_on: format!("{} via Link ({})", host.name, host.gpu_label()),
    })
}

/// Serve an incoming `"train.run"` Link RPC on this host PC: unpack the dataset
/// zip, run Krea 2 training on this PC's GPU, stream progress events + live
/// preview PNGs back to the requesting PC, and transfer the finished `.safetensors`.
///
/// The job comes from another device, so nothing in it is taken as given: its
/// settings are brought into range ([`Krea2JobConfig::sanitized`]), the
/// archive is unpacked within limits, and when the call is over — finished,
/// failed or cancelled — none of the other person's images, captions or LoRA
/// remain on this PC, and nothing was added to this PC's own LoRA list.
#[cfg(not(target_os = "macos"))]
pub(crate) fn serve_remote(call: &crate::link::Incoming, ctx: &egui::Context) -> Result<Value, String> {
    if krea2::training_in_progress() {
        return Err("This host is already training a LoRA. Try again when it finishes.".into());
    }
    let gpu = gpu::detect_local_gpu();
    if !gpu.can_train_krea2() {
        return Err(format!(
            "This host ({}) doesn't have enough VRAM for Krea 2 training (needs {MIN_KREA2_VRAM_LABEL} or more).",
            gpu.label()
        ));
    }
    let install = krea2::inspect_install();
    if !install.ready() {
        return Err(format!(
            "Krea 2 trainer isn't set up on this host yet (open Settings → AI Training on this PC and click Set up Krea 2 Trainer). Missing: {}.",
            install.missing_summary().join(", ")
        ));
    }

    let job: Krea2JobConfig = call
        .body
        .get("job")
        .cloned()
        .ok_or_else(|| "Missing training job configuration".to_string())
        .and_then(|v| serde_json::from_value::<Krea2JobConfig>(v).map_err(|e| format!("Invalid training config: {e}")))?
        .sanitized();

    let zip_blob = call
        .blobs
        .iter()
        .find(|(n, _)| n == "dataset.zip")
        .map(|(_, p)| p.clone())
        .ok_or("Missing dataset.zip upload")?;

    let work = crate::link::job_dir("train-host");
    let work_c = work.clone();
    let _remove_work = OnDrop(move || {
        let _ = std::fs::remove_dir_all(&work_c);
    });
    let ds_dir = work.join("dataset");
    krea2::extract_dataset_zip(&zip_blob, &ds_dir, krea2::DATASET_MAX_FILES, krea2::DATASET_MAX_BYTES)?;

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
            EngineEvent::Checkpoint { step, .. } => {
                call.event(json!({
                    "kind": "log",
                    "text": format!("Saved checkpoint at step {step}"),
                }));
            }
        }
        ctx.request_repaint();
    };
    let run = krea2::run_training(&ds_dir, &job, &gpu, RunFor::LinkPeer, &cancel, &mut emit)?;

    // `blob` returns once the file is sent, so the run can go right after.
    let sent = match &run.final_lora {
        Some(lora_path) => {
            call.event(json!({ "kind": "stage", "text": "Sending trained LoRA back…" }));
            call.blob(&format!("{}.safetensors", job.lora_name), lora_path)
        }
        None => Ok(()),
    };
    krea2::discard_run(&run.run_dir);
    sent?;
    Ok(json!({
        "ok": true,
        "lora": job.lora_name,
        "gpu": gpu.label(),
    }))
}

// ---------------------------------------------------------------------------
// Settings → AI Training tab UI + Live Preview Side-by-Side Inspector
// ---------------------------------------------------------------------------

/// Render the AI Training tab inside the Settings window (zero tab icons; uses
/// the unified Settings cards, pills, and segmented controls).
pub fn settings_tab(
    ui: &mut egui::Ui,
    settings: &mut crate::settings::Settings,
    train: &mut TrainState,
    current_folder: Option<&Path>,
) {
    use crate::settings::{
        accent_button, bold, button, hint, pill_field, pill_number, row, row_sep, row_with, section, segmented,
        segmented_centered, status_pill, toggle_row,
    };

    train.refresh_hw_if_needed(ui.ctx());
    if !train.scanned_once && !train.scanning_links {
        train.trigger_link_scan(settings.link.port, ui.ctx());
    }

    train.refresh_dataset_scan(&settings.train.dataset_folder, ui.ctx());
    let dataset_warning = train.dataset_warning(&settings.train.job.trigger_word);

    let resolved = train.resolve_target(&settings.train, settings.link.use_training);

    // -----------------------------------------------------------------------
    // 1. Model & Compute (Krea 2 + Link Auto-VRAM Router)
    // -----------------------------------------------------------------------
    section(ui, "Model & compute", |ui| {
        row_with(
            ui,
            "Base model",
            Some("Trains on Krea 2 RAW (12.9B DiT) with anti-crunch locks; runs cleanly on Krea 2 Turbo."),
            PILL_W,
            |ui| {
                status_pill(ui, "Krea 2", BLUE);
            },
        );
        row_sep(ui);

        let local_sub = if train.local_gpu.can_train_krea2() {
            let plan = gpu::plan_for_vram(train.local_gpu.vram_total_gb, train.install.turbo_dit.is_some());
            format!("{} — {}", train.local_gpu.label(), plan.tier_label)
        } else {
            format!(
                "{} — below the {MIN_KREA2_VRAM_LABEL} minimum; Link will look for the highest-VRAM PC.",
                train.local_gpu.label()
            )
        };
        row_with(ui, "This PC", Some(&local_sub), PILL_W, |ui| {
            if train.local_gpu.can_train_krea2() {
                status_pill(ui, &format!("{:.0} GB VRAM", train.local_gpu.vram_total_gb), GREEN);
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
        let modes = [
            (ComputeMode::Auto, ComputeMode::Auto.label()),
            (ComputeMode::MostVram, ComputeMode::MostVram.label()),
            (ComputeMode::LocalOnly, ComputeMode::LocalOnly.label()),
            (ComputeMode::SpecificLink, ComputeMode::SpecificLink.label()),
        ];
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
        if matches!(resolved, ResolvedTarget::Local(_)) || !train.install.ready() {
            row_sep(ui);
            if train.setup_running {
                row_with(ui, "Setting up Krea 2 trainer", Some(&train.setup_stage), 104.0, |ui| {
                    // (Laid out from the right: the button, then the spinner before it.)
                    if button(ui, "Cancel").clicked() {
                        train.setup_cancel.store(true, Ordering::SeqCst);
                    }
                    ui.add(egui::Spinner::new().size(14.0).color(MUTED()));
                });
            } else if train.install.ready() {
                let turbo_note = if train.install.turbo_dit.is_some() {
                    "Krea 2 RAW, Qwen3-VL 4B, Qwen-Image VAE, and Krea 2 Turbo previews ready."
                } else {
                    "Krea 2 RAW, Qwen3-VL 4B, and Qwen-Image VAE ready."
                };
                row_with(ui, "Local trainer", Some(turbo_note), PILL_W, |ui| {
                    status_pill(ui, "Ready", GREEN);
                });
            } else {
                // What is missing goes under the row, the card's whole width:
                // beside the button it was a column a few words wide.
                row(ui, "Local trainer setup", None, |ui| {
                    if accent_button(ui, "Set up Krea 2").clicked() {
                        train.start_local_setup(ui.ctx());
                    }
                });
                ui.add_space(4.0);
                hint(ui, &format!("Still to download: {}.", train.install.missing_summary().join(", ")));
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
            hint(ui, "Choose a folder of images (with optional .txt captions).");
        } else {
            one_line(ui, folder, MUTED(), 12.0);
        }

        if let Some(scan) = &train.dataset_scan {
            ui.add_space(4.0);
            let summary = format!(
                "{} image{} · {} captioned (.txt)",
                scan.image_count,
                if scan.image_count == 1 { "" } else { "s" },
                scan.captioned_count
            );
            let col = if scan.image_count >= 8 && dataset_warning.is_none() { GREEN } else { AMBER };
            ui.label(egui::RichText::new(summary).color(col).size(12.0));
            if let Some(w) = &dataset_warning {
                hint(ui, w);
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
                egui::TextEdit::singleline(&mut settings.train.job.lora_name)
                    .id(egui::Id::new("train_lora_name"))
                    .hint_text("my_character"),
            );
        });
        row_sep(ui);
        row_with(ui, "Trigger word", Some("Short unique word used in prompts (e.g. ohwx)."), 190.0, |ui| {
            pill_field(
                ui,
                182.0,
                egui::TextEdit::singleline(&mut settings.train.job.trigger_word)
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
        row_sep(ui);
        toggle_row(
            ui,
            "Anti-crunch Krea 2 Turbo lock",
            Some("Freezes boundary & timestep layers so trained LoRAs stay crisp without edge noise on Krea 2 Turbo."),
            &mut settings.train.job.anti_crunch,
        );

        // Collapsible advanced tuning.
        row_sep(ui);
        let adv_label = if train.advanced_open { "Hide advanced settings" } else { "Advanced settings…" };
        if ui
            .add(egui::Button::new(egui::RichText::new(adv_label).color(MUTED()).size(12.0)).frame(false))
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .clicked()
        {
            train.advanced_open = !train.advanced_open;
        }
        if train.advanced_open {
            ui.add_space(6.0);
            // Number boxes in the look of the window's other fields; a row
            // keeps only as much room for one as it needs, the text gets the rest.
            row_with(ui, "Total steps", Some("Character: 1200–2000 · Max Detail: 2500."), 96.0, |ui| {
                pill_number(ui, 88.0, egui::DragValue::new(&mut settings.train.job.steps).range(100..=6000).speed(50));
            });
            row_sep(ui);
            row_with(ui, "Preview & checkpoint every", Some("Steps between live preview snapshots."), 96.0, |ui| {
                pill_number(ui, 88.0, egui::DragValue::new(&mut settings.train.job.preview_every).range(50..=1000).speed(25));
            });
            row_sep(ui);
            row_with(ui, "Learning rate", Some("Default 1e-4 (use 5e-5 if previews look over-baked)."), 110.0, |ui| {
                pill_number(
                    ui,
                    102.0,
                    egui::DragValue::new(&mut settings.train.job.learning_rate)
                        .range(1e-5..=5e-4)
                        .speed(5e-6)
                        .fixed_decimals(5),
                );
            });
            row_sep(ui);
            row_with(ui, "LoRA rank / alpha", Some("Krea 2 official default is 32 / 32."), 150.0, |ui| {
                // Laid out from the right, so alpha goes in first to read
                // "rank / alpha" like the label.
                ui.spacing_mut().item_spacing.x = 6.0;
                pill_number(ui, 62.0, egui::DragValue::new(&mut settings.train.job.alpha).range(4..=128).speed(4));
                ui.label(egui::RichText::new("/").color(MUTED()));
                pill_number(ui, 62.0, egui::DragValue::new(&mut settings.train.job.rank).range(8..=128).speed(4));
            });
            row_sep(ui);
            row_with(ui, "Max bucket resolution", Some("1024px gives the sharpest eyes, hair, and textures."), 166.0, |ui| {
                let res_opts = [(768u32, "768px"), (1024u32, "1024px")];
                segmented(ui, "train_res", &mut settings.train.job.resolution, &res_opts, 76.0);
            });
            row_sep(ui);
            // The prompt under its label, the card's whole width: beside it,
            // the label and its note were squeezed into a few words a line.
            ui.label(egui::RichText::new("Subject preview prompt").color(TEXT()).font(bold(13.5)));
            ui.add_space(3.0);
            ui.label(egui::RichText::new("Optional — leave blank for an automatic prompt.").color(MUTED()).size(12.0));
            ui.add_space(8.0);
            let prompt_w = ui.available_width();
            pill_field(
                ui,
                prompt_w,
                egui::TextEdit::singleline(&mut settings.train.job.prompt_subject).hint_text("Auto from trigger…"),
            );
        }
    });

    // -----------------------------------------------------------------------
    // 3. Live Training, Quality Verdict & Live Previews
    // -----------------------------------------------------------------------
    section(ui, "Live training & preview", |ui| {
        let can_start = !train.running
            && !train.setup_running
            && train.dataset_scan.as_ref().is_some_and(|s| s.image_count > 0)
            && match &resolved {
                ResolvedTarget::Local(_) => train.install.ready(),
                ResolvedTarget::Remote(h) => h.training_ready,
                ResolvedTarget::Unavailable(_) => false,
            };

        ui.horizontal(|ui| {
            if train.running {
                if crate::scan::pill(ui, "Stop & keep checkpoint", crate::scan::Pill::Outline, None, true).clicked() {
                    train.run_cancel.store(true, Ordering::SeqCst);
                }
                ui.add_space(6.0);
                ui.add(egui::Spinner::new().size(14.0).color(MUTED()));
            } else {
                if crate::scan::pill(ui, "Start Krea 2 training", crate::scan::Pill::Accent, None, can_start).clicked() {
                    train.start_training(&settings.train, resolved.clone(), ui.ctx());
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

        // Finished output card.
        if let Some(out) = train.last_outcome.clone() {
            ui.add_space(8.0);
            row_sep(ui);
            // The file's name, not its whole path: a path has nowhere to
            // break and came out a few letters a line. Open folder shows where.
            let file = |p: &PathBuf| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let sub = match (&out.installed_to_comfy, &out.final_lora) {
                (Some(p), _) => format!("{} — ready in Generate → Krea 2.", file(p)),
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
            let log_lbl = if train.logs_open { "Hide trainer log" } else { "Show trainer log…" };
            if ui
                .add(egui::Button::new(egui::RichText::new(log_lbl).color(MUTED()).size(11.5)).frame(false))
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .clicked()
            {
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
            python: if mode == "setup" { None } else { there("python") },
            musubi_dir: there("musubi"),
            raw_dit: there("raw"),
            turbo_dit: None,
            text_encoder: there("te"),
            vae: there("vae"),
        };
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
        match mode {
            "link" => {
                settings.train.compute_mode = ComputeMode::SpecificLink;
                settings.train.preferred_host_key = "Studio-PC".into();
            }
            "advanced" => st.advanced_open = true,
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
                st.recompute_health();
                st.error = Some("Krea 2 trainer exited with an error: torch.OutOfMemoryError: CUDA out of memory. Checkpoints saved before that are in /models/training/runs/a_rather_long_name_for_a_lora_of_mine_20261205_141500/output.".into());
                st.logs = vec!["a_very_long_log_line_without_any_space_in_it_".repeat(6)];
                st.logs_open = true;
                if mode == "done" {
                    st.last_outcome = Some(RunOutcome {
                        final_lora: there("/models/training/runs/a_rather_long_name_for_a_lora_of_mine_20261205_141500/output/a_rather_long_name_for_a_lora_of_mine.safetensors"),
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
        for mode in ["idle", "link", "advanced", "setup", "running", "done"] {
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

    #[test]
    fn most_vram_mode_picks_bigger_link_pc_even_when_local_can_train() {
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
