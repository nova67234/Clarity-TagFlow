//! Training runs on disk: what a run's folder holds, whether an app is still
//! using it, and what is left of the runs that came before.
//!
//! A run's folder (`training/runs/<name>_<time>` for one trained on this PC,
//! `training/remote_runs/…` for one a Link PC trained for it) holds:
//! - `run.json` — what was asked for and how it ended ([`RunManifest`]);
//! - `loss.csv` — `step,loss`, a line per step the trainer reported;
//! - `run.lock` — held, locked, by the app for as long as the run is going;
//! - the previews and checkpoints themselves.
//!
//! The lock is what tells a run that is still going from one whose app was
//! closed, or crashed, under it: only the second kind may be tidied up
//! ([`tidy_orphans`]) or deleted.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

use super::health::PromptRole;
use super::krea2::{self, Krea2JobConfig};

pub const MANIFEST_FILE: &str = "run.json";
pub const LOSS_FILE: &str = "loss.csv";
pub const LOCK_FILE: &str = "run.lock";

/// A run folder from before runs kept a lock (v6.2.19) is left alone for this
/// long after anything in it last changed: the app that made it may still be
/// open and training, and nothing else says so.
const LEGACY_QUIET: Duration = Duration::from_secs(24 * 3600);

/// How a run ended, or that it hasn't.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum RunStatus {
    #[default]
    Running,
    Finished,
    /// The user stopped it.
    Stopped,
    Failed,
    /// The app closed, or crashed, while it was training.
    Interrupted,
}

impl RunStatus {
    pub fn label(self) -> &'static str {
        match self {
            RunStatus::Running => "Training",
            RunStatus::Finished => "Finished",
            RunStatus::Stopped => "Stopped",
            RunStatus::Failed => "Failed",
            RunStatus::Interrupted => "Interrupted",
        }
    }
}

/// What a run was asked to do and how it went (`run.json`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RunManifest {
    pub job: Krea2JobConfig,
    /// The folder of images the user chose (not the staged copy).
    pub dataset_folder: String,
    pub include_subfolders: bool,
    /// When it started, as shown in the list (`2026-12-19 19:41`).
    pub started: String,
    pub ran_on: String,
    pub status: RunStatus,
    pub error: String,
    /// The last step the trainer reported (counting any steps a run this one
    /// continues had already done).
    pub last_step: u32,
    /// Trained for another PC's request never happens here; this is whether a
    /// Link PC did the training for this one.
    pub remote: bool,
    /// The run folder this one continues, when it continues one.
    pub continued_from: String,
    /// The LoRA files this run put into ComfyUI's LoRAs folder (names only).
    pub installed: Vec<String>,
}

impl RunManifest {
    pub fn load(dir: &Path) -> Option<RunManifest> {
        serde_json::from_slice(&std::fs::read(dir.join(MANIFEST_FILE)).ok()?).ok()
    }

    /// Written whole or not at all (a temp file, renamed).
    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        let text = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        let tmp = dir.join(format!("{MANIFEST_FILE}.tmp"));
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, dir.join(MANIFEST_FILE))
    }

    /// The step the run was to end at.
    pub fn total_steps(&self) -> u32 {
        self.job.step_offset.saturating_add(self.job.steps)
    }
}

/// Take a run folder's lock. `None` when another app (or another run in this
/// one) holds it, or the file can't be made.
fn lock_run(dir: &Path) -> Option<File> {
    let file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join(LOCK_FILE)).ok()?;
    file.try_lock().ok()?;
    Some(file)
}

/// Whether an app is training in `dir` right now.
pub fn is_busy(dir: &Path) -> bool {
    let Ok(file) = std::fs::OpenOptions::new().write(true).open(dir.join(LOCK_FILE)) else {
        // No lock file: not a run of this version (see [`LEGACY_QUIET`]).
        return false;
    };
    match file.try_lock() {
        Ok(()) => {
            let _ = file.unlock();
            false
        }
        Err(std::fs::TryLockError::WouldBlock) => true,
        // Can't tell: the safe answer is "leave it alone".
        Err(std::fs::TryLockError::Error(_)) => true,
    }
}

/// A run being written: holds the folder's lock, and keeps `run.json` and
/// `loss.csv` as the run goes.
pub struct RunLog {
    dir: PathBuf,
    pub manifest: RunManifest,
    lock: Option<File>,
    losses: Option<File>,
    last_loss_step: Option<u32>,
}

impl RunLog {
    /// Start writing a run in `dir` (made if it isn't there).
    pub fn start(dir: &Path, mut manifest: RunManifest) -> RunLog {
        let _ = std::fs::create_dir_all(dir);
        let lock = lock_run(dir);
        manifest.status = RunStatus::Running;
        manifest.last_step = manifest.last_step.max(manifest.job.step_offset);
        let _ = manifest.save(dir);
        let losses = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(LOSS_FILE)).ok();
        RunLog { dir: dir.to_path_buf(), manifest, lock, losses, last_loss_step: None }
    }

    /// The trainer reported `step` (and, usually, the loss at it).
    pub fn progress(&mut self, step: u32, loss: Option<f32>) {
        self.manifest.last_step = self.manifest.last_step.max(step);
        if let (Some(loss), Some(file)) = (loss, self.losses.as_mut())
            && loss.is_finite()
            && self.last_loss_step != Some(step)
        {
            self.last_loss_step = Some(step);
            let _ = writeln!(file, "{step},{loss}");
        }
    }

    /// Let go of the files held open in the folder, so the folder can be
    /// removed (Windows won't delete a folder with an open file in it).
    pub fn release(&mut self) {
        self.losses = None;
        self.lock = None;
    }

    /// The run is over: say how in `run.json`, if the folder is still there
    /// (a run that failed with nothing to keep has had its folder removed).
    pub fn finish(mut self, status: RunStatus, error: &str, installed: Option<&Path>) {
        self.release();
        if !self.dir.is_dir() {
            return;
        }
        self.manifest.status = status;
        self.manifest.error = error.to_string();
        if let Some(name) = installed.and_then(|p| p.file_name()) {
            self.manifest.installed.push(name.to_string_lossy().into_owned());
        }
        let _ = self.manifest.save(&self.dir);
    }
}

/// One LoRA file a run saved.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    /// The step it was saved at, counted from the first run's first step.
    pub step: u32,
    pub path: PathBuf,
    /// The finished LoRA rather than one saved along the way.
    pub is_final: bool,
}

/// A past (or present) run, as the tab lists it.
#[derive(Clone, Debug)]
pub struct RunInfo {
    pub dir: PathBuf,
    /// The LoRA's name.
    pub name: String,
    pub manifest: Option<RunManifest>,
    pub status: RunStatus,
    /// An app is (or, for a run from before v6.2.19, may be) training in it:
    /// it can be looked at, not deleted.
    pub busy: bool,
    pub when: String,
    pub modified: SystemTime,
    pub remote: bool,
    pub last_step: u32,
    /// 0 when it isn't known (a run from before v6.2.19).
    pub total_steps: u32,
    pub checkpoints: Vec<Checkpoint>,
    pub preview_count: usize,
}

impl RunInfo {
    /// Steps a run this one continues had already trained.
    pub fn step_offset(&self) -> u32 {
        self.manifest.as_ref().map_or(0, |m| m.job.step_offset)
    }
}

/// A run folder's name without the `_YYYYMMDD_HHMMSS` it ends with.
fn name_of_run_folder(folder: &str) -> &str {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let mut parts = folder.rsplitn(3, '_');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(time), Some(date), Some(name)) if time.len() == 6 && date.len() == 8 && digits(time) && digits(date) => name,
        _ => folder,
    }
}

/// The step in `ckpt_000250.safetensors` (what a Link host's checkpoints are
/// saved as on this PC).
pub(crate) fn remote_checkpoint_step(file_name: &str) -> Option<u32> {
    let digits = file_name.strip_prefix("ckpt_")?.strip_suffix(".safetensors")?;
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then(|| digits.parse().ok()).flatten()
}

/// `(step, prompt)` in `preview_000250_1.png` (a Link host's previews).
pub(crate) fn remote_preview(file_name: &str) -> Option<(u32, PromptRole)> {
    let stem = file_name.strip_prefix("preview_")?.strip_suffix(".png")?;
    let (step, role) = stem.split_once('_')?;
    Some((step.parse().ok()?, PromptRole::from_index(role.parse().ok()?)))
}

fn files_in(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> =
        std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    files.sort();
    files
}

fn file_name(path: &Path) -> &str {
    path.file_name().and_then(|n| n.to_str()).unwrap_or("")
}

/// Every LoRA file a run saved, earliest first, the finished one last. Steps
/// count from the first run's first step (`offset` is what came before this
/// run); the finished LoRA is at `total`, or at the last checkpoint's step
/// when `total` isn't known.
pub fn run_checkpoints(dir: &Path, name: &str, offset: u32, total: u32) -> Vec<Checkpoint> {
    let mut found = Vec::new();
    let mut finished = None;
    // Trained here: `output/<name>-step00000250.safetensors`, `output/<name>.safetensors`.
    let finished_name = format!("{name}.safetensors");
    let step_prefix = format!("{name}-step");
    for path in files_in(&dir.join("output")) {
        let file = file_name(&path);
        if file == finished_name {
            finished = Some(path);
        } else if let Some(step) = file
            .strip_prefix(&step_prefix)
            .and_then(|rest| rest.strip_suffix(".safetensors"))
            .filter(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|digits| digits.parse::<u32>().ok())
        {
            found.push(Checkpoint { step: offset.saturating_add(step), path, is_final: false });
        }
    }
    // Trained on a Link PC: `ckpt_000250.safetensors`, and the finished LoRA
    // under its own name.
    for path in files_in(dir) {
        let file = file_name(&path);
        if let Some(step) = remote_checkpoint_step(file) {
            found.push(Checkpoint { step, path, is_final: false });
        } else if file.ends_with(".safetensors") {
            finished = Some(path);
        }
    }
    found.sort_by_key(|c| c.step);
    if let Some(path) = finished {
        let last = found.last().map_or(offset, |c| c.step);
        let step = if total > 0 { total } else { last };
        found.push(Checkpoint { step, path, is_final: true });
    }
    found
}

/// Every preview picture a run drew: `(step, prompt, file)`, in that order,
/// one per step and prompt (the trainer draws a second when a step also ends
/// an epoch; the later one is kept).
pub fn run_previews(dir: &Path, offset: u32) -> Vec<(u32, PromptRole, PathBuf)> {
    let role_index = |r: PromptRole| match r {
        PromptRole::Subject => 0,
        PromptRole::NewScene => 1,
        PromptRole::Control => 2,
    };
    let mut found: Vec<(u32, PromptRole, PathBuf)> = Vec::new();
    let mut add = |step: u32, role: PromptRole, path: PathBuf| {
        found.retain(|(s, r, _)| !(*s == step && *r == role));
        found.push((step, role, path));
    };
    for path in files_in(&dir.join("output").join("sample")) {
        if !file_name(&path).to_ascii_lowercase().ends_with(".png") {
            continue;
        }
        // A name without a step in it (an epoch's own sample) can't be placed.
        let (step, role) = krea2::parse_sample_filename(&path, u32::MAX);
        if step != u32::MAX {
            add(offset.saturating_add(step), role, path);
        }
    }
    for path in files_in(dir) {
        if let Some((step, role)) = remote_preview(file_name(&path)) {
            add(step, role, path);
        }
    }
    found.sort_by_key(|(step, role, _)| (*step, role_index(*role)));
    found
}

/// A run's loss curve from `loss.csv`, thinned to at most `most` points.
pub fn read_losses(dir: &Path, most: usize) -> Vec<(u32, f32)> {
    let Ok(text) = std::fs::read_to_string(dir.join(LOSS_FILE)) else {
        return Vec::new();
    };
    let all: Vec<(u32, f32)> = text
        .lines()
        .filter_map(|line| {
            let (step, loss) = line.split_once(',')?;
            Some((step.trim().parse().ok()?, loss.trim().parse().ok()?))
        })
        .collect();
    if most == 0 || all.len() <= most {
        return all;
    }
    let every = all.len().div_ceil(most);
    let last = all.len() - 1;
    all.iter().enumerate().filter(|(i, _)| i % every == 0 || *i == last).map(|(_, p)| *p).collect()
}

/// When anything in `dir` last changed: the folder itself, what is in it, and
/// what is in its folders (a run writes two levels down, `output/sample/`).
fn last_touched(dir: &Path) -> SystemTime {
    fn newest(dir: &Path, depth: u32, best: &mut SystemTime) {
        let modified = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
        if let Some(t) = modified(dir) {
            *best = (*best).max(t);
        }
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                if depth > 0 {
                    newest(&path, depth - 1, best);
                }
            } else if let Some(t) = modified(&path) {
                *best = (*best).max(t);
            }
        }
    }
    let mut best = SystemTime::UNIX_EPOCH;
    newest(dir, 2, &mut best);
    best
}

/// Whether a run folder without a lock file may still have an (older) app
/// training in it.
fn maybe_in_use_by_an_older_app(dir: &Path, now: SystemTime) -> bool {
    !dir.join(LOCK_FILE).exists()
        && !dir.join(MANIFEST_FILE).exists()
        && (dir.join("dataset").exists() || dir.join("cache").exists())
        // (Touched after `now` was read is as busy as it gets.)
        && now.duration_since(last_touched(dir)).map_or(true, |quiet| quiet < LEGACY_QUIET)
}

/// Whether a run folder must be left alone: an app is training in it, or —
/// for a folder from before runs kept a lock — may be.
pub fn in_use(dir: &Path) -> bool {
    is_busy(dir) || maybe_in_use_by_an_older_app(dir, SystemTime::now())
}

fn describe_run(dir: &Path, remote: bool, now: SystemTime) -> RunInfo {
    let folder = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let manifest = RunManifest::load(dir);
    let name = match &manifest {
        Some(m) if !m.job.lora_name.is_empty() => m.job.clean_name(),
        _ => name_of_run_folder(&folder).to_string(),
    };
    let offset = manifest.as_ref().map_or(0, |m| m.job.step_offset);
    let total = manifest.as_ref().map_or(0, RunManifest::total_steps);
    // A run that was stopped early has its LoRA at the step it got to (a
    // Link host sends the latest checkpoint as the LoRA).
    let finished_at = match &manifest {
        Some(m) if m.status != RunStatus::Finished && m.last_step > 0 => m.last_step.min(total),
        _ => total,
    };
    let checkpoints = run_checkpoints(dir, &name, offset, finished_at);
    let locked = is_busy(dir);
    let busy = locked || maybe_in_use_by_an_older_app(dir, now);
    let status = match &manifest {
        Some(m) if m.status == RunStatus::Running && !locked => RunStatus::Interrupted,
        Some(m) => m.status,
        None if checkpoints.iter().any(|c| c.is_final) => RunStatus::Finished,
        None if busy => RunStatus::Running,
        None => RunStatus::Interrupted,
    };
    let modified = std::fs::metadata(dir).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
    let when = match &manifest {
        Some(m) if !m.started.is_empty() => m.started.clone(),
        _ => chrono::DateTime::<chrono::Local>::from(modified).format("%Y-%m-%d %H:%M").to_string(),
    };
    let last_step = checkpoints
        .iter()
        .map(|c| c.step)
        .chain(manifest.as_ref().map(|m| m.last_step))
        .max()
        .unwrap_or(0);
    RunInfo {
        dir: dir.to_path_buf(),
        name,
        remote: manifest.as_ref().map_or(remote, |m| m.remote),
        status,
        busy,
        when,
        modified,
        last_step,
        total_steps: total,
        preview_count: run_previews(dir, offset).len(),
        checkpoints,
        manifest,
    }
}

fn run_folders(parent: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(parent).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect()
}

/// The runs in `parent`, newest first.
pub fn list_runs_in(parent: &Path, remote: bool, now: SystemTime) -> Vec<RunInfo> {
    let mut runs: Vec<RunInfo> = run_folders(parent).iter().map(|dir| describe_run(dir, remote, now)).collect();
    runs.sort_by_key(|run| std::cmp::Reverse(run.modified));
    runs
}

/// Every run this PC keeps: the ones trained here and the ones a Link PC
/// trained for it, newest first. Reads the disk — call it off the UI thread.
pub fn list_runs() -> Vec<RunInfo> {
    let root = krea2::training_root();
    let now = SystemTime::now();
    let mut runs = list_runs_in(&root.join("runs"), false, now);
    runs.extend(list_runs_in(&root.join("remote_runs"), true, now));
    runs.sort_by_key(|run| std::cmp::Reverse(run.modified));
    runs
}

/// Delete a run's folder — unless an app is training in it, or it isn't one
/// of this app's run folders at all.
pub fn delete_run(dir: &Path) -> Result<(), String> {
    let root = krea2::training_root();
    let ours = [root.join("runs"), root.join("remote_runs")].iter().any(|parent| dir.parent() == Some(parent.as_path()));
    if !ours {
        return Err("That isn't a training run's folder.".into());
    }
    if is_busy(dir) || maybe_in_use_by_an_older_app(dir, SystemTime::now()) {
        return Err("That run is still training.".into());
    }
    std::fs::remove_dir_all(dir).map_err(|e| format!("Couldn't delete the run: {e}"))
}

/// Tidy what runs that never got to finish left behind in `parent`: the
/// staged copy of the images and the caches always go; a run with nothing
/// saved goes entirely; one with checkpoints is kept and marked interrupted.
/// With `keep_results` off (a Link peer's runs) the whole folder goes.
///
/// A run an app is still training in is never touched. Returns how many
/// folders were tidied.
pub fn tidy_orphans_in(parent: &Path, keep_results: bool, now: SystemTime) -> usize {
    let mut tidied = 0;
    for dir in run_folders(parent) {
        if is_busy(&dir) || maybe_in_use_by_an_older_app(&dir, now) {
            continue;
        }
        if !keep_results {
            // Before v6.2.19 these had no lock either: only once quiet.
            let quiet = now.duration_since(last_touched(&dir)).is_ok_and(|q| q >= LEGACY_QUIET);
            if (dir.join(LOCK_FILE).exists() || quiet) && std::fs::remove_dir_all(&dir).is_ok() {
                tidied += 1;
            }
            continue;
        }
        let manifest = RunManifest::load(&dir);
        let unfinished = manifest.as_ref().is_some_and(|m| m.status == RunStatus::Running);
        let leftovers = dir.join("dataset").exists() || dir.join("cache").exists();
        if !unfinished && !leftovers {
            continue;
        }
        let _ = std::fs::remove_dir_all(dir.join("dataset"));
        let _ = std::fs::remove_dir_all(dir.join("cache"));
        let run = describe_run(&dir, false, now);
        if run.checkpoints.is_empty() && run.preview_count == 0 {
            let _ = std::fs::remove_dir_all(&dir);
        } else if let Some(mut m) = manifest
            && unfinished
        {
            m.status = RunStatus::Interrupted;
            m.last_step = m.last_step.max(run.last_step);
            let _ = m.save(&dir);
        }
        tidied += 1;
    }
    tidied
}

/// [`tidy_orphans_in`] for every folder runs are kept in. Reads and writes
/// the disk — call it off the UI thread.
pub fn tidy_orphans() -> usize {
    let root = krea2::training_root();
    let now = SystemTime::now();
    tidy_orphans_in(&root.join("runs"), true, now)
        + tidy_orphans_in(&root.join("remote_runs"), true, now)
        + tidy_orphans_in(&root.join("link_runs"), false, now)
}

/// Bytes free on the drive `path` is (or will be) on.
pub fn free_space(path: &Path) -> Option<u64> {
    drive_of(path).map(|d| d.free)
}

/// A drive, as far as saving to it goes.
pub struct Drive {
    pub free: u64,
    /// Its file system is FAT32, which holds no file of 4 GB or more.
    pub fat32: bool,
}

/// The drive `path` is (or will be) on.
pub fn drive_of(path: &Path) -> Option<Drive> {
    let mut there = path;
    while !there.exists() {
        there = there.parent()?;
    }
    let abs = std::fs::canonicalize(there).ok()?;
    // Windows answers `\\?\C:\…`; drives are listed as `C:\`.
    let abs = match abs.to_string_lossy().strip_prefix(r"\\?\") {
        Some(plain) => PathBuf::from(plain),
        None => abs,
    };
    let disks = sysinfo::Disks::new_with_refreshed_list();
    disks
        .list()
        .iter()
        .filter(|d| abs.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| Drive {
            free: d.available_space(),
            // (Linux calls it by its driver.)
            fat32: ["FAT32", "vfat", "msdos"].iter().any(|n| d.file_system().eq_ignore_ascii_case(n)),
        })
}

/// An error saying so when `path`'s drive has less than `need` bytes free.
/// A drive whose free space can't be read is let through.
pub fn check_free_space(path: &Path, need: u64, what: &str) -> Result<(), String> {
    match free_space(path) {
        Some(free) if free < need => Err(format!(
            "Not enough disk space for {what}: {:.1} GB free, about {:.1} GB needed.",
            free as f64 / 1e9,
            need as f64 / 1e9
        )),
        _ => Ok(()),
    }
}

/// Keeps the computer from going to sleep for as long as it lives. A run is
/// hours long, and a PC left alone for that long goes to sleep by default —
/// which stops the trainer (and a Link run's connection) mid-way.
///
/// Made and dropped on the thread doing the work: on Windows the request
/// belongs to the thread that made it.
pub struct KeepAwake {
    #[cfg(not(windows))]
    helper: Option<std::process::Child>,
}

impl KeepAwake {
    pub fn new() -> KeepAwake {
        #[cfg(windows)]
        {
            set_thread_execution_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
            KeepAwake {}
        }
        #[cfg(not(windows))]
        {
            KeepAwake { helper: sleep_inhibitor() }
        }
    }
}

impl Default for KeepAwake {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for KeepAwake {
    fn drop(&mut self) {
        #[cfg(windows)]
        set_thread_execution_state(ES_CONTINUOUS);
        #[cfg(not(windows))]
        if let Some(mut helper) = self.helper.take() {
            let _ = helper.kill();
            let _ = helper.wait();
        }
    }
}

#[cfg(windows)]
const ES_CONTINUOUS: u32 = 0x8000_0000;
#[cfg(windows)]
const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;

#[cfg(windows)]
fn set_thread_execution_state(flags: u32) {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetThreadExecutionState(flags: u32) -> u32;
    }
    // SAFETY: a plain Win32 call that takes flags and changes only this
    // thread's power request.
    unsafe {
        SetThreadExecutionState(flags);
    }
}

/// A helper process that holds the system's "don't sleep" request and goes
/// away with this app: `caffeinate` on macOS, `systemd-inhibit` on Linux.
/// `None` where neither is there — the run goes on, the PC may sleep.
#[cfg(not(windows))]
fn sleep_inhibitor() -> Option<std::process::Child> {
    use std::process::{Command, Stdio};
    let me = std::process::id().to_string();
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut cmd = Command::new("caffeinate");
        cmd.args(["-i", "-w", &me]);
        cmd
    };
    #[cfg(not(target_os = "macos"))]
    let mut cmd = {
        let mut cmd = Command::new("systemd-inhibit");
        cmd.args([
            "--what=sleep:idle",
            "--who=Clarity TagFlow",
            "--why=Training a LoRA",
            // Ends by itself when this app does.
            "tail",
            &format!("--pid={me}"),
            "-f",
            "/dev/null",
        ]);
        cmd
    };
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("clarity_runs_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn touch(path: &Path) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"x").unwrap();
    }

    fn job(name: &str, steps: u32, offset: u32) -> Krea2JobConfig {
        Krea2JobConfig { lora_name: name.into(), steps, step_offset: offset, ..Default::default() }
    }

    #[test]
    fn a_run_folders_name_loses_its_time() {
        assert_eq!(name_of_run_folder("mira_20261219_194134"), "mira");
        assert_eq!(name_of_run_folder("my_style_v2_20261219_194134"), "my_style_v2");
        // Not a time: kept whole.
        assert_eq!(name_of_run_folder("mira_2026_194134"), "mira_2026_194134");
        assert_eq!(name_of_run_folder("mira"), "mira");
    }

    #[test]
    fn a_run_being_written_is_busy_until_it_ends() {
        let dir = scratch("busy").join("mira_20261219_194134");
        assert!(!is_busy(&dir));
        let mut log = RunLog::start(&dir, RunManifest { job: job("mira", 500, 0), ..Default::default() });
        assert!(is_busy(&dir));
        log.progress(10, Some(0.5));
        log.progress(10, Some(0.4)); // the same step again: one line
        log.progress(20, None);
        log.progress(30, Some(f32::NAN));
        log.progress(40, Some(0.25));
        log.finish(RunStatus::Stopped, "", Some(Path::new("/loras/mira_2.safetensors")));
        assert!(!is_busy(&dir));

        let saved = RunManifest::load(&dir).unwrap();
        assert_eq!((saved.status, saved.last_step), (RunStatus::Stopped, 40));
        assert_eq!(saved.installed, ["mira_2.safetensors"]);
        assert_eq!(read_losses(&dir, 0), vec![(10, 0.5), (40, 0.25)]);
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn a_run_whose_folder_was_removed_is_not_written_back() {
        let dir = scratch("gone").join("mira_20261219_194134");
        let mut log = RunLog::start(&dir, RunManifest::default());
        // What a failed run with nothing to keep does: drop the files, remove
        // the folder, then report how it ended.
        log.release();
        std::fs::remove_dir_all(&dir).unwrap();
        log.finish(RunStatus::Failed, "boom", None);
        assert!(!dir.exists());
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn checkpoints_and_previews_are_found_in_both_layouts() {
        let parent = scratch("layouts");
        // Trained here, continuing a run that had done 500 steps.
        let here = parent.join("mira_20261219_194134");
        for f in ["mira-step00000250.safetensors", "mira-step00000500.safetensors", "mira.safetensors", "other.safetensors", "mira-step00000250.txt"] {
            touch(&here.join("output").join(f));
        }
        for f in [
            "mira_000250_00_20261219200000_42_000.png",
            "mira_000250_02_20261219200100_777_000.png",
            // The same step and prompt drawn again as the epoch ended: the later one counts.
            "mira_000250_00_20261219200200_42_000.png",
            "mira_e000000_01_20261219194500_1337_000.png",
            "mira_e000004_01_20261219201500_1337_000.png",
            "notes.txt",
        ] {
            touch(&here.join("output").join("sample").join(f));
        }
        let found = run_checkpoints(&here, "mira", 500, 1500);
        let steps: Vec<(u32, bool)> = found.iter().map(|c| (c.step, c.is_final)).collect();
        assert_eq!(steps, vec![(750, false), (1000, false), (1500, true)]);
        assert!(found[2].path.ends_with("mira.safetensors"));
        // Without a total, the finished LoRA sits at the last checkpoint.
        assert_eq!(run_checkpoints(&here, "mira", 0, 0).last().map(|c| c.step), Some(500));

        let previews = run_previews(&here, 500);
        let at: Vec<(u32, PromptRole)> = previews.iter().map(|(s, r, _)| (*s, *r)).collect();
        assert_eq!(at, vec![(500, PromptRole::NewScene), (750, PromptRole::Subject), (750, PromptRole::Control)]);
        assert!(previews[1].2.ends_with("mira_000250_00_20261219200200_42_000.png"));

        // Trained on a Link PC: steps are already whole-run steps.
        let there = parent.join("mira_20261220_090000");
        for f in ["ckpt_000750.safetensors", "ckpt_001000.safetensors", "mira.safetensors", "preview_000500_1.png", "preview_000750_0.png", "run.json.tmp"] {
            touch(&there.join(f));
        }
        let found = run_checkpoints(&there, "mira", 500, 1500);
        assert_eq!(found.iter().map(|c| (c.step, c.is_final)).collect::<Vec<_>>(), vec![(750, false), (1000, false), (1500, true)]);
        let at: Vec<(u32, PromptRole)> = run_previews(&there, 500).iter().map(|(s, r, _)| (*s, *r)).collect();
        assert_eq!(at, vec![(500, PromptRole::NewScene), (750, PromptRole::Subject)]);
        let _ = std::fs::remove_dir_all(&parent);
    }

    #[test]
    fn a_long_loss_curve_is_thinned_but_keeps_its_end() {
        let dir = scratch("losses");
        let text: String = (1..=5000).map(|s| format!("{s},{}\n", 1.0 / s as f32)).collect();
        std::fs::write(dir.join(LOSS_FILE), format!("{text}not a line\n,\n")).unwrap();
        let thin = read_losses(&dir, 600);
        assert!(thin.len() <= 601, "{}", thin.len());
        assert_eq!((thin[0].0, thin.last().unwrap().0), (1, 5000));
        assert_eq!(read_losses(&dir, 0).len(), 5000);
        assert!(read_losses(&dir.join("missing"), 600).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn runs_are_listed_with_how_they_ended() {
        let parent = scratch("list");
        let now = SystemTime::now();
        // Finished, with its manifest.
        let done = parent.join("mira_20261219_100000");
        touch(&done.join("output").join("mira.safetensors"));
        RunManifest { job: job("mira", 1500, 0), status: RunStatus::Finished, started: "2026-12-19 10:00".into(), ..Default::default() }
            .save(&done)
            .unwrap();
        // The app closed under this one: its manifest still says running, nobody holds its lock.
        let cut = parent.join("style_20261219_110000");
        touch(&cut.join("output").join("style-step00000200.safetensors"));
        touch(&cut.join(LOCK_FILE));
        RunManifest { job: job("style", 1200, 0), status: RunStatus::Running, ..Default::default() }.save(&cut).unwrap();
        // Still going.
        let going = parent.join("live_20261219_120000");
        let log = RunLog::start(&going, RunManifest { job: job("live", 1000, 0), ..Default::default() });

        let runs = list_runs_in(&parent, false, now);
        let by_name = |n: &str| runs.iter().find(|r| r.name == n).unwrap();
        assert_eq!((by_name("mira").status, by_name("mira").busy, by_name("mira").total_steps), (RunStatus::Finished, false, 1500));
        assert_eq!(by_name("mira").when, "2026-12-19 10:00");
        assert_eq!((by_name("style").status, by_name("style").last_step), (RunStatus::Interrupted, 200));
        assert_eq!((by_name("live").status, by_name("live").busy), (RunStatus::Running, true));
        drop(log);
        let _ = std::fs::remove_dir_all(&parent);
    }

    #[test]
    fn only_runs_nobody_is_training_in_are_tidied() {
        let parent = scratch("orphans");
        let now = SystemTime::now();
        let later = now + LEGACY_QUIET + Duration::from_secs(60);
        let staged = |dir: &Path| {
            touch(&dir.join("dataset").join("img_0000.png"));
            touch(&dir.join("cache").join("img_0000.safetensors"));
        };
        let manifest = |name: &str| RunManifest { job: job(name, 1000, 0), ..Default::default() };

        // Crashed with a checkpoint saved: kept, without the staged images.
        let kept = parent.join("kept_20261219_100000");
        staged(&kept);
        touch(&kept.join("output").join("kept-step00000100.safetensors"));
        touch(&kept.join(LOCK_FILE));
        manifest("kept").save(&kept).unwrap();
        // Crashed before saving anything: goes.
        let empty = parent.join("empty_20261219_110000");
        staged(&empty);
        touch(&empty.join(LOCK_FILE));
        manifest("empty").save(&empty).unwrap();
        // Training right now.
        let live = parent.join("live_20261219_120000");
        staged(&live);
        let log = RunLog::start(&live, manifest("live"));
        // From before runs had a lock, and changed a moment ago: an older app may be in it.
        let legacy = parent.join("old_20261219_130000");
        staged(&legacy);
        touch(&legacy.join("output").join("old-step00000100.safetensors"));
        // A finished run has nothing to tidy.
        let done = parent.join("done_20261219_090000");
        touch(&done.join("output").join("done.safetensors"));

        assert_eq!(tidy_orphans_in(&parent, true, now), 2);
        assert!(!kept.join("dataset").exists() && !kept.join("cache").exists());
        assert!(kept.join("output").join("kept-step00000100.safetensors").is_file());
        assert_eq!(RunManifest::load(&kept).unwrap().status, RunStatus::Interrupted);
        assert_eq!(RunManifest::load(&kept).unwrap().last_step, 100);
        assert!(!empty.exists());
        assert!(live.join("dataset").is_dir(), "a run that is training was touched");
        assert!(legacy.join("dataset").is_dir(), "an older app's run was touched while it may be training");
        assert!(done.join("output").join("done.safetensors").is_file());
        // A second pass finds nothing more.
        assert_eq!(tidy_orphans_in(&parent, true, now), 0);

        // A day later the old one counts as abandoned too.
        assert_eq!(tidy_orphans_in(&parent, true, later), 1);
        assert!(!legacy.join("dataset").exists());
        assert!(legacy.join("output").join("old-step00000100.safetensors").is_file());
        assert!(live.join("dataset").is_dir());
        drop(log);

        // A Link peer's leftovers go whole — never while one is training.
        let link = scratch("orphans_link");
        let theirs = link.join("theirs_20261219_100000");
        staged(&theirs);
        touch(&theirs.join(LOCK_FILE));
        let serving = link.join("serving_20261219_110000");
        let serving_log = RunLog::start(&serving, manifest("serving"));
        assert_eq!(tidy_orphans_in(&link, false, now), 1);
        assert!(!theirs.exists() && serving.is_dir());
        drop(serving_log);
        let _ = std::fs::remove_dir_all(&parent);
        let _ = std::fs::remove_dir_all(&link);
    }

    #[test]
    fn only_a_run_folder_can_be_deleted() {
        let dir = scratch("delete");
        touch(&dir.join("keep.txt"));
        assert!(delete_run(&dir).unwrap_err().contains("isn't a training run"));
        assert!(dir.join("keep.txt").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn free_space_is_read_for_a_folder_that_isnt_there_yet() {
        let dir = std::env::temp_dir().join("clarity_runs_not_made_yet").join("deeper");
        let free = free_space(&dir);
        assert!(free.is_some_and(|bytes| bytes > 0), "{free:?}");
        assert!(check_free_space(&dir, 1, "a test").is_ok());
        let err = check_free_space(&dir, u64::MAX, "the Krea 2 model").unwrap_err();
        assert!(err.contains("Not enough disk space for the Krea 2 model"), "{err}");
    }

    #[test]
    fn keeping_awake_is_taken_and_given_back() {
        // Nothing to observe from here beyond it not failing.
        let awake = KeepAwake::new();
        drop(awake);
    }
}
