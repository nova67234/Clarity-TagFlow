//! Where the app's files are saved (Settings → Advanced settings): the AI
//! models, ComfyUI, Pixal3D, chats, pictures and settings can all move to a
//! folder of the user's choice, on another drive say.
//!
//! The folder in the user's profile ([`home`]) then is a link to the chosen
//! one. So every path to it stays right: the app's own, and those written into
//! things it set up (Python environments keep their full path, ComfyUI's
//! settings do too).
//!
//! A move is a copy made while the app is used as always, then the switch. That
//! waits for a restart, as nothing may have a file open: a small window of its
//! own ([`window`]) copies what changed since, puts the link in place, and only
//! once it works deletes the old folder. Up to there the old one stays as it
//! was, and anything that goes wrong leads back to it.

mod files;
pub mod view;
mod window;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

use eframe::egui;
use serde::{Deserialize, Serialize};

use files::{Progress, Stop};

const FOLDER: &str = "Clarity TagFlow";
/// Tells the app to open with a move still to finish (see [`window`]).
const LATER: &str = "--move-later";

/// Where the app looks for its files: the real folder, or a link to it.
#[cfg(not(test))]
fn home() -> PathBuf {
    dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join(FOLDER)
}

/// Tests never get to see the real one.
#[cfg(test)]
fn home() -> PathBuf {
    std::env::temp_dir().join(format!("clarity_no_home_{}", std::process::id())).join(FOLDER)
}

/// The folder the files really are in.
fn place(home: &Path) -> PathBuf {
    match fs::read_link(home) {
        Ok(to) if files::is_link(home) => to,
        _ => home.to_path_buf(),
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// `path` with `end` after its name.
fn beside(path: &Path, end: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(end);
    path.with_file_name(name)
}

/// A move under way, written down beside [`home`] so it outlives the app.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
struct Plan {
    from: PathBuf,
    to: PathBuf,
    stage: Stage,
    /// When its copy began.
    since: SystemTime,
    /// The folder to move to was filled by this move, not by the user.
    copied: bool,
    /// Where the switch puts the old folder first: nothing finds it there, and
    /// a program that still has a file open in it keeps it from moving. On the
    /// same drive that's its new place already.
    aside: PathBuf,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
enum Stage {
    /// The app copies, in the background.
    Copying,
    /// All that's left is the switch.
    Ready,
    /// The switch began. The files are in `aside` if that's there, else still in
    /// `from`.
    Switching,
    /// The files are in their new place, and the old ones go.
    Cleaning,
}

impl Plan {
    fn new(from: PathBuf, to: PathBuf) -> Plan {
        let aside = free_name(&from);
        Plan { from, to, stage: Stage::Copying, since: SystemTime::now(), copied: false, aside }
    }

    fn file(home: &Path) -> PathBuf {
        beside(home, ".move.json")
    }

    fn read(home: &Path) -> Option<Plan> {
        serde_json::from_slice(&fs::read(Plan::file(home)).ok()?).ok()
    }

    fn save(&self, home: &Path) -> Result<(), String> {
        let (file, new) = (Plan::file(home), beside(home, ".move.new"));
        let json = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        fs::write(&new, json)
            .and_then(|()| fs::rename(&new, &file))
            .map_err(|e| format!("Couldn't write {}: {e}", file.display()))
    }

    fn done(home: &Path) {
        let _ = fs::remove_file(Plan::file(home));
        let _ = fs::remove_file(beside(home, ".move.lock"));
    }

    /// Where the copy is made: in its place, or beside it when that's still
    /// taken by the link (moving back to the user's profile).
    fn copy(&self, home: &Path) -> PathBuf {
        if self.to == home { beside(home, ".new") } else { self.to.clone() }
    }
}

/// Only one program at a time works on a move, as the app can be open twice:
/// whoever has this file locked.
static TURN: Mutex<Option<fs::File>> = Mutex::new(None);

/// Lock the file, unless another program has it.
fn turn(home: &Path) -> Option<fs::File> {
    let file = fs::OpenOptions::new().create(true).truncate(false).write(true).open(beside(home, ".move.lock")).ok()?;
    file.try_lock().is_ok().then_some(file)
}

/// Take the turn for as long as this program runs, or until [`end_turn`].
fn take_turn(home: &Path) -> bool {
    let mut mine = lock(&TURN);
    if mine.is_none() {
        *mine = turn(home);
    }
    mine.is_some()
}

fn end_turn() {
    *lock(&TURN) = None;
}

/// A name beside `path` that nothing has yet.
fn free_name(path: &Path) -> PathBuf {
    (1..)
        .map(|n| beside(path, &if n == 1 { ".old".to_string() } else { format!(".old {n}") }))
        .find(|name| fs::symlink_metadata(name).is_err())
        .expect("there's always one more")
}

/// Whether a folder holds the app's files.
fn has_files(dir: &Path) -> bool {
    dir.join("tools").is_dir() || dir.join("data").is_dir()
}

fn is_empty(dir: &Path) -> bool {
    fs::read_dir(dir).is_ok_and(|mut entries| entries.next().is_none())
}

/// Where the files go when the user picks the folder `picked`: into a folder of
/// their own there. `size` and `biggest` are the bytes to move and those of the
/// biggest file.
fn check(home: &Path, picked: &Path, size: u64, biggest: u64) -> Result<PathBuf, String> {
    let from = place(home);
    let own = picked.file_name().is_some_and(|n| n.eq_ignore_ascii_case(FOLDER));
    let to = if own && (is_empty(picked) || picked == from || picked == home) {
        picked.to_path_buf()
    } else {
        picked.join(FOLDER)
    };
    if to == from {
        return Err("Your files are already there.".into());
    }
    // (Back to the user's profile, only the link is in the way.)
    if to != home {
        // (The link to them can be picked as well as the folder.)
        if [from.as_path(), home].iter().any(|inside| picked.starts_with(inside)) {
            return Err("That's inside the folder that moves. Pick one somewhere else.".into());
        }
        if files::on_network(&to) {
            return Err("That's a network drive. Pick a drive that's in this PC or plugged into it.".into());
        }
        if fs::symlink_metadata(&to).is_ok() && !is_empty(&to) {
            return Err(format!("There's a \"{FOLDER}\" folder with files in it there already. Pick another folder."));
        }
    }
    match files::same_drive(&from, to.parent().unwrap_or(picked)) {
        Ok(true) => return Ok(to),
        Ok(false) => {}
        Err(e) => return Err(format!("Can't save there: {e}")),
    }
    if let Some(drive) = crate::train::runs::drive_of(&to) {
        // The biggest file it can hold is a byte short of 4 GB.
        if drive.fat32 && biggest >= u64::from(u32::MAX) {
            return Err("That drive is FAT32, which can't hold files over 4 GB. Format it as NTFS or exFAT first.".into());
        }
        // Some room for what's made while it copies.
        let need = size + 2_000_000_000;
        if drive.free < need {
            return Err(format!("Not enough room there: {} free, {} needed.", view::size(drive.free), view::size(need)));
        }
    }
    Ok(to)
}

/// The move the app is making, if any.
static MOVE: Mutex<Option<Arc<Move>>> = Mutex::new(None);

struct Move {
    to: PathBuf,
    progress: Progress,
    state: Mutex<State>,
    begun: Instant,
}

#[derive(Clone, PartialEq, Debug)]
enum State {
    Copying,
    /// All there: a restart switches over.
    Ready,
    Failed(String),
    /// Given up: the copy goes.
    Undoing,
}

/// Start moving the files to `to` (see [`check`]).
fn start(home: &Path, to: PathBuf, ctx: &egui::Context) -> Result<(), String> {
    if Plan::read(home).is_some() || !take_turn(home) {
        return Err("The last move is still being finished. Try again in a minute, or restart the app first.".into());
    }
    let from = place(home);
    let plan = Plan::new(from, to);
    plan.save(home)?;
    carry_on(home, plan, ctx);
    Ok(())
}

/// Go on with `plan`, from wherever it is.
fn carry_on(home: &Path, plan: Plan, ctx: &egui::Context) {
    let state = if plan.stage == Stage::Copying { State::Copying } else { State::Ready };
    let ours = Arc::new(Move {
        to: plan.to.clone(),
        progress: Progress::default(),
        state: Mutex::new(state.clone()),
        begun: Instant::now(),
    });
    *lock(&MOVE) = Some(ours.clone());
    if state == State::Ready {
        return;
    }
    let (home, ctx) = (home.to_path_buf(), ctx.clone());
    std::thread::spawn(move || {
        let _awake = crate::train::runs::KeepAwake::new();
        let ended = make_copy(&home, plan, &ours.progress);
        let mut state = lock(&ours.state);
        match ended {
            // (It can be given up in the very moment it's done.)
            _ if *state == State::Undoing => {
                drop(state);
                undo(&home);
            }
            Ok(()) => *state = State::Ready,
            Err(Stop::Failed(why)) => *state = State::Failed(why),
            Err(Stop::Cancelled) => *state = State::Failed("It was stopped.".into()),
        }
        ctx.request_repaint();
    });
}

/// Copy the files to where `plan` says, and note that they're there.
fn make_copy(home: &Path, mut plan: Plan, progress: &Progress) -> Result<(), Stop> {
    let copy = plan.copy(home);
    let near = copy.parent().unwrap_or(&copy).to_path_buf();
    // On the same drive there's nothing to copy: the switch gives the folder
    // its new name.
    let same = files::same_drive(&plan.from, &near)
        .map_err(|e| Stop::Failed(format!("Can't save to {}: {e}", near.display())))?;
    if !same {
        // (It was empty when it was picked.)
        plan.copied = true;
        plan.save(home).map_err(Stop::Failed)?;
        files::sync(&plan.from, &copy, None, progress)?;
        // Again, for what changed meanwhile: that leaves little for the switch.
        files::sync(&plan.from, &copy, None, progress)?;
    }
    plan.stage = Stage::Ready;
    plan.save(home).map_err(Stop::Failed)
}

/// Give a move up before its switch: the copy goes, and the files stay where
/// they always were.
fn undo(home: &Path) {
    if let Some(plan) = Plan::read(home) {
        let copy = plan.copy(home);
        // (Never the files themselves.)
        if plan.copied && copy != place(home) && copy != plan.from {
            let _ = files::remove(&copy, &Progress::default());
        }
    }
    Plan::done(home);
    end_turn();
    *lock(&MOVE) = None;
}

/// The user gives the move up.
fn cancel(home: &Path, ctx: &egui::Context) {
    let Some(ours) = lock(&MOVE).clone() else { return };
    let was = std::mem::replace(&mut *lock(&ours.state), State::Undoing);
    ours.progress.stop();
    // Its own thread undoes it while there's one.
    if matches!(was, State::Ready | State::Failed(_)) {
        let (home, ctx) = (home.to_path_buf(), ctx.clone());
        std::thread::spawn(move || {
            undo(&home);
            ctx.request_repaint();
        });
    }
}

/// Try again after it failed.
fn retry(home: &Path, ctx: &egui::Context) {
    match Plan::read(home) {
        Some(plan) => carry_on(home, plan, ctx),
        None => *lock(&MOVE) = None,
    }
}

/// The app is up: go on with a copy it was closed on, and delete an old folder
/// that couldn't go yet.
pub fn resume(ctx: &egui::Context) {
    let home = home();
    let Some(plan) = Plan::read(&home) else { return };
    // (Another window of the app has it.)
    if !take_turn(&home) {
        return;
    }
    if plan.stage != Stage::Cleaning {
        carry_on(&home, plan, ctx);
    } else if switched(&home, &plan) {
        std::thread::spawn(move || {
            clean(&home, &plan, &Progress::default());
            end_turn();
        });
    }
}

fn state() -> Option<State> {
    let moving = lock(&MOVE).clone();
    moving.map(|m| lock(&m.state).clone())
}

/// How the move is, for the row that leads to the page it's on.
pub fn note() -> Option<&'static str> {
    Some(match state()? {
        State::Copying => "Your files are being moved.",
        State::Ready => "Your files are copied. Restart to finish the move.",
        State::Failed(_) => "Moving your files stopped.",
        State::Undoing => "Cancelling the move of your files.",
    })
}

/// The same, for the dot at that tab.
pub fn tab_dot() -> crate::settings::TabDot {
    use crate::settings::TabDot;
    match state() {
        None => TabDot::None,
        Some(State::Copying | State::Undoing) => TabDot::Active,
        Some(State::Ready | State::Failed(_)) => TabDot::Alert,
    }
}

/// The switch, from any point an earlier try got to. Nothing may use the files.
/// On an error they are where they were before, and it can be tried again.
fn switch(home: &Path, plan: &mut Plan, progress: &Progress) -> Result<(), String> {
    if !switched(home, plan) {
        if let Err(why) = take_over(home, plan, progress) {
            put_back(home, plan)?;
            return Err(why);
        }
        plan.stage = Stage::Cleaning;
        plan.save(home)?;
    }
    clean(home, plan, progress);
    Ok(())
}

/// The old folder goes. It's still there after if some program has a file in it
/// open by now: the app has another go at it each time it starts.
fn clean(home: &Path, plan: &Plan, progress: &Progress) {
    progress.cleaning.store(true, Relaxed);
    // (On the same drive there's none: it's the files' new place.)
    let none = [&plan.to, &plan.copy(home), &place(home)].contains(&&plan.aside);
    if none || files::remove(&plan.aside, progress).is_ok() {
        Plan::done(home);
    }
}

/// Whether the files are in their new place already.
fn switched(home: &Path, plan: &Plan) -> bool {
    if plan.to == home {
        !files::is_link(home) && has_files(home) && !plan.copy(home).exists()
    } else {
        files::is_link(home) && place(home) == plan.to && plan.to.is_dir()
    }
}

/// Get ready for the switch: decide where the old folder goes meanwhile.
fn set_out(home: &Path, plan: &mut Plan, copy: &Path) -> Result<(), String> {
    if !plan.from.is_dir() {
        return Err(not_there(&plan.from));
    }
    let taken = fs::symlink_metadata(copy).is_ok() && !is_empty(copy);
    if taken && !plan.copied {
        return Err(format!("{} has files in it by now. Cancel the move and pick another folder.", copy.display()));
    }
    // Without a copy, on the same drive, a new name is all it takes.
    let whole = !plan.copied && files::same_drive(&plan.from, copy.parent().unwrap_or(copy)).unwrap_or(false);
    if whole {
        let _ = fs::remove_dir(copy); // (Empty, if it's there at all.)
    }
    plan.aside = if whole { copy.to_path_buf() } else { free_name(&plan.from) };
    plan.copied |= !whole;
    plan.stage = Stage::Switching;
    plan.save(home)
}

fn take_over(home: &Path, plan: &mut Plan, progress: &Progress) -> Result<(), String> {
    let copy = plan.copy(home);
    let near = copy.parent().unwrap_or(&copy);
    if !near.is_dir() {
        return Err(not_there(near));
    }
    if plan.stage != Stage::Switching {
        set_out(home, plan, &copy)?;
    }
    if !plan.aside.is_dir() {
        if !plan.from.is_dir() {
            return Err(not_there(&plan.from));
        }
        rename_when_free(&plan.from, &plan.aside)?;
    }
    if plan.aside != copy {
        match files::sync(&plan.aside, &copy, Some(plan.since), progress) {
            Ok(()) => {}
            Err(Stop::Failed(why)) => return Err(why),
            Err(Stop::Cancelled) => return Err("Stopped.".into()),
        }
    }
    clear(home)?;
    if plan.to == home {
        rename_when_free(&copy, home)?;
    } else {
        files::link(home, &plan.to).map_err(|e| format!("Couldn't link to {}: {e}", plan.to.display()))?;
    }
    // Through the link, as the app will.
    if has_files(home) { Ok(()) } else { Err(format!("The files can't be opened from {}.", plan.to.display())) }
}

fn not_there(dir: &Path) -> String {
    format!("{} isn't there. Is its drive plugged in?", dir.display())
}

/// Make way at `path`: a link goes. A folder is what an app made that was
/// started in the middle of a switch, found no files and began anew: it's kept,
/// under a free name.
fn clear(path: &Path) -> Result<(), String> {
    if files::is_link(path) {
        files::unlink(path).map_err(|e| format!("Couldn't change {}: {e}", path.display()))
    } else if path.exists() {
        rename_when_free(path, &free_name(path))
    } else {
        Ok(())
    }
}

/// Rename the folder `from`, which can't be done while any program has a file
/// in it open: the app may only just be closing.
fn rename_when_free(from: &Path, to: &Path) -> Result<(), String> {
    let patience = if cfg!(test) { Duration::from_millis(300) } else { Duration::from_secs(20) };
    let since = Instant::now();
    loop {
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(_) if since.elapsed() < patience => std::thread::sleep(Duration::from_millis(200)),
            Err(e) => {
                return Err(format!(
                    "Something is still using your files: another Clarity TagFlow window, or a program or folder window \
                     that has them open. Close it and try again. ({e})"
                ));
            }
        }
    }
}

/// After a switch that failed half way: the files get their old name and place
/// back. What was copied stays, for the next try.
fn put_back(home: &Path, plan: &mut Plan) -> Result<(), String> {
    if plan.stage != Stage::Switching {
        return Ok(()); // It never began.
    }
    let mut back = || {
        if plan.aside.is_dir() {
            clear(&plan.from)?;
            rename_when_free(&plan.aside, &plan.from)?;
        }
        if plan.from != home && place(home) != plan.from {
            clear(home)?;
            files::link(home, &plan.from).map_err(|e| e.to_string())?;
        }
        plan.stage = Stage::Ready;
        plan.save(home)
    };
    back().map_err(|e| format!("Your files are in {}, but they couldn't be put back yet: {e}", plan.aside.display()))
}

/// A restart to finish the move was asked for (see [`restart_if_asked`]).
static RESTART: AtomicBool = AtomicBool::new(false);

/// Close the app, and open it again once the switch is made.
fn restart(ctx: &egui::Context) {
    RESTART.store(true, Relaxed);
    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
}

/// The app stays open after all.
pub fn stay() {
    RESTART.store(false, Relaxed);
}

/// The app is closing for the switch: nothing should be left running that uses
/// its files.
pub fn restarting() -> bool {
    RESTART.load(Relaxed)
}

/// The app has closed: start it again if that was asked for.
pub fn restart_if_asked() {
    if restarting() {
        open_app(&[]);
    }
}

fn open_app(args: &[&str]) {
    end_turn();
    if let Err(e) = crate::link::background::start_on_its_own(args) {
        eprintln!("[save place] couldn't start the app again: {e}");
    }
}

/// What the program has to do before it can be the app.
enum First {
    /// Finish a move.
    Switch(Plan),
    /// Find the files: the drive they're on isn't there.
    Missing(PathBuf),
}

fn first(home: &Path, later: bool) -> Option<First> {
    if let Some(plan) = Plan::read(home) {
        match plan.stage {
            Stage::Ready if !later => return Some(First::Switch(plan)),
            Stage::Switching => return Some(First::Switch(plan)),
            _ => {}
        }
    }
    let place = place(home);
    (files::is_link(home) && !place.is_dir()).then_some(First::Missing(place))
}

/// Before anything else touches the files: finish a move, or ask for the drive
/// they're on. True when this was all the program was started for.
pub fn at_start() -> bool {
    let home = home();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |arg: &str| args.iter().any(|a| a == arg);
    // Link's background copy has no window: it goes on with the files where
    // they are, and has nothing to serve while they're nowhere.
    let background = has(crate::link::background::FLAG);
    // The same for a second window of the app: the first has the move. Only a
    // switch that has begun can't wait.
    let mine = Plan::read(&home).is_some() && take_turn(&home);
    let Some(first) = first(&home, background || !mine || has(LATER)) else {
        end_turn(); // (The app takes it again, see `resume`.)
        return false;
    };
    if matches!(first, First::Switch(_)) && !mine {
        return true; // Its window is open already.
    }
    if !background {
        window::show(home, first);
    }
    true
}

#[cfg(test)]
mod tests;
