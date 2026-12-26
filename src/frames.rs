//! Videos into images: every frame of a video saved as a picture, in a new
//! folder next to it. The work behind Find Issues' Video frames tab
//! (src/scan/frames.rs, shown with Settings → Files & Safety → Advanced
//! settings).
//!
//! ffmpeg does the reading, run as a program of its own. The app plays videos
//! with VLC, but VLC has no way to hand over *every* frame: played, it runs at
//! the video's own speed and drops frames when it's late; converting, it
//! evens out the frame rate (a video with a varying one lost a third of its
//! frames). `-fps_mode passthrough` is each frame of the file, once.
//!
//! A PC without ffmpeg gets the build the Python package imageio-ffmpeg
//! carries for its system, from PyPI, on first use ([`get_tool`]).

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

/// Room always left on the drive: a job that would eat into it isn't
/// started, and one that gets there stops.
const KEEP_FREE: u64 = 2_000_000_000;
/// More images than this and it asks first, saying how many and how big.
const ASK_ABOVE: u64 = 3_000;

/// What the frames are saved as.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Format {
    /// Close to the video's own quality, at a fraction of PNG's size.
    #[default]
    Jpg,
    /// Every pixel as decoded.
    Png,
}

impl Format {
    fn ext(self) -> &'static str {
        match self {
            Format::Jpg => "jpg",
            Format::Png => "png",
        }
    }

    /// About how many bytes a `w` × `h` frame takes.
    fn bytes(self, w: u32, h: u32) -> u64 {
        let pixels = f64::from(w) * f64::from(h);
        (pixels * if self == Format::Png { 1.2 } else { 0.2 }) as u64
    }
}

/// What the worker tells the window.
#[derive(Debug, PartialEq)]
pub enum Note {
    /// ffmpeg is on its way, this many percent of it here.
    Getting(u32),
    /// About how much this will make; it goes on once told to ([`Job::go`]).
    Ask { images: u64, bytes: u64 },
    /// On to video `at` (counting from 1) of `of`.
    Video { at: usize, of: usize, path: PathBuf },
    /// `images` saved from it so far, and how far through it that is (0 to 1).
    Images { images: u64, part: Option<f32> },
    /// Done with a video.
    Finished(Extracted),
    /// All of it is over; why, if it had to stop.
    Done(Option<String>),
}

/// What came of one video.
#[derive(Clone, Debug, PartialEq)]
pub struct Extracted {
    pub video: PathBuf,
    /// Where its images are, if there are any.
    pub dir: Option<PathBuf>,
    pub images: u64,
    /// Why it isn't all of them.
    pub problem: Option<String>,
}

/// An extraction under way.
pub struct Job {
    pub notes: Receiver<Note>,
    cancel: std::sync::Arc<AtomicBool>,
    go: mpsc::Sender<()>,
}

impl Job {
    /// Turn every one of `videos` into images, on a thread of its own.
    /// `wake` is called after each note.
    pub fn start(videos: Vec<PathBuf>, format: Format, wake: impl Fn() + Send + 'static) -> Job {
        let (tx, notes) = mpsc::channel();
        let (go, went) = mpsc::channel();
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        std::thread::spawn(move || {
            let mut tell = |n: Note| {
                let _ = tx.send(n);
                wake();
            };
            let why = run(&videos, format, &stop, &went, &mut tell).err();
            tell(Note::Done(why));
        });
        Job { notes, cancel, go }
    }

    /// The answer to [`Note::Ask`]: go ahead.
    pub fn go(&self) {
        let _ = self.go.send(());
    }

    /// One that only says what a test has it say; what it was told comes
    /// back.
    #[cfg(test)]
    pub fn stand_in() -> (Job, mpsc::Sender<Note>, Receiver<()>) {
        let (tx, notes) = mpsc::channel();
        let (go, went) = mpsc::channel();
        (Job { notes, cancel: Default::default(), go }, tx, went)
    }

    #[cfg(test)]
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// Stop. What's been saved stays.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

fn run(
    videos: &[PathBuf],
    format: Format,
    cancel: &AtomicBool,
    went: &Receiver<()>,
    tell: &mut dyn FnMut(Note),
) -> Result<(), String> {
    let stopped = || cancel.load(Ordering::Relaxed);
    let tool = match find_tool() {
        Some(t) => t,
        None => {
            tell(Note::Getting(0));
            get_tool(cancel, &mut |pct| tell(Note::Getting(pct)))?
        }
    };

    // What's ahead: big jobs ask first, and one the drive has no room for
    // doesn't start.
    let mut found: Vec<(&PathBuf, Result<Info, String>)> = Vec::new();
    let (mut images, mut bytes) = (0, 0);
    for v in videos {
        if stopped() {
            return Ok(());
        }
        let info = probe(&tool, v);
        if let Ok(i) = &info {
            images += i.frames().unwrap_or(0);
            bytes += i.frames().unwrap_or(0) * format.bytes(i.w, i.h);
        }
        found.push((v, info));
    }
    if let Some(free) = videos.first().and_then(|v| crate::train::runs::free_space(v.parent()?))
        && bytes + KEEP_FREE > free
    {
        return Err(format!(
            "There isn't room for this: it would take about {}, and the drive has {} free.",
            size(bytes),
            size(free)
        ));
    }
    if images > ASK_ABOVE {
        tell(Note::Ask { images, bytes });
        loop {
            match went.recv_timeout(Duration::from_millis(100)) {
                Ok(()) => break,
                Err(RecvTimeoutError::Timeout) if !stopped() => {}
                Err(_) => return Ok(()),
            }
        }
    }

    let of = found.len();
    for (i, (video, info)) in found.into_iter().enumerate() {
        if stopped() {
            break;
        }
        tell(Note::Video { at: i + 1, of, path: video.clone() });
        let done = match info {
            Ok(info) => extract(&tool, video, &info, format, cancel, &mut |images, part| {
                tell(Note::Images { images, part });
            }),
            Err(why) => Extracted { video: video.clone(), dir: None, images: 0, problem: Some(why) },
        };
        // A full drive ends the whole job, not just this video.
        let full = done.problem.as_deref() == Some(DRIVE_FULL);
        tell(Note::Finished(done));
        if full {
            return Err(DRIVE_FULL.to_string());
        }
    }
    Ok(())
}

const DRIVE_FULL: &str = "The drive is almost full, so it stopped.";

/// `n` bytes in words: "340 MB", "14 GB".
pub fn size(n: u64) -> String {
    match n as f64 {
        n if n >= 9.95e9 => format!("{:.0} GB", n / 1e9),
        n if n >= 9.995e8 => format!("{:.1} GB", n / 1e9),
        n => format!("{:.0} MB", (n / 1e6).max(1.0)),
    }
}

// ---------------------------------------------------------------------------
// One video
// ---------------------------------------------------------------------------

/// What ffmpeg says of a video.
#[derive(Debug, PartialEq)]
struct Info {
    w: u32,
    h: u32,
    secs: Option<f64>,
    fps: Option<f64>,
    /// The video says which colour matrix it was made with.
    tagged: bool,
}

impl Info {
    /// About how many frames there are.
    fn frames(&self) -> Option<u64> {
        Some((self.secs? * self.fps?).round() as u64)
    }

    /// The matrix its colours were made with. One that doesn't say follows
    /// the convention players go by: HD is BT.709, anything smaller BT.601
    /// (ffmpeg would take BT.601 for both, tinting HD video).
    fn matrix(&self) -> &'static str {
        match self.tagged {
            true => "auto",
            false if self.w >= 1280 || self.h >= 720 => "bt709",
            false => "bt601",
        }
    }
}

fn probe(tool: &Path, video: &Path) -> Result<Info, String> {
    let out = command(tool)
        .args(["-hide_banner", "-i"])
        .arg(file_url(video))
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("Couldn't run ffmpeg: {e}"))?;
    // Without an output file it always "fails"; what it says is the answer.
    parse_info(&String::from_utf8_lossy(&out.stderr)).ok_or_else(|| "Couldn't read this video".to_string())
}

fn parse_info(said: &str) -> Option<Info> {
    let line = said.lines().find(|l| l.contains("Stream #") && l.contains(": Video:") && !l.contains("(attached pic)"))?;
    let after = line.split(": Video:").nth(1)?;
    // "1920x1080" among the comma-separated facts, alone or before "[SAR …]".
    let (w, h) = after.split([',', ' ']).find_map(|word| {
        let (w, h) = word.split_once('x')?;
        Some((w.parse::<u32>().ok().filter(|w| *w > 0)?, h.parse::<u32>().ok().filter(|h| *h > 0)?))
    })?;
    let fps = after.split(',').find_map(|f| f.trim().strip_suffix(" fps")?.trim().parse::<f64>().ok());
    let secs = said.lines().find_map(|l| {
        let time = l.trim().strip_prefix("Duration: ")?.split(',').next()?;
        let mut parts = time.split(':').map(|p| p.parse::<f64>().ok());
        Some(parts.next()?? * 3600.0 + parts.next()?? * 60.0 + parts.next()??)
    });
    let tagged = ["bt709", "bt470bg", "smpte170m", "smpte240m", "bt2020", "fcc", "gbr"].iter().any(|m| after.contains(m));
    Some(Info { w, h, secs, fps, tagged })
}

/// Save every frame of `video` into a new folder next to it. `on` hears how
/// many there are so far, and how far through the video that is.
fn extract(
    tool: &Path,
    video: &Path,
    info: &Info,
    format: Format,
    cancel: &AtomicBool,
    on: &mut dyn FnMut(u64, Option<f32>),
) -> Extracted {
    let mut said = String::new();
    let got = extract_with(["-fps_mode", "passthrough"], tool, video, info, format, cancel, on, &mut said);
    // Its name before ffmpeg 5.1, which some Linux systems still have.
    if got.images == 0 && said.contains("fps_mode") {
        return extract_with(["-vsync", "0"], tool, video, info, format, cancel, on, &mut said);
    }
    got
}

/// [`extract`], with `each_once` as ffmpeg's way to say "each frame once".
/// What it complained about goes in `said`.
#[allow(clippy::too_many_arguments)]
fn extract_with(
    each_once: [&str; 2],
    tool: &Path,
    video: &Path,
    info: &Info,
    format: Format,
    cancel: &AtomicBool,
    on: &mut dyn FnMut(u64, Option<f32>),
    said: &mut String,
) -> Extracted {
    let result = |dir: Option<PathBuf>, images, problem| Extracted { video: video.to_path_buf(), dir, images, problem };
    let dir = match new_folder(video) {
        Ok(d) => d,
        Err(e) => return result(None, 0, Some(format!("Couldn't make a folder next to it: {e}"))),
    };
    let stem = video.file_stem().unwrap_or_default().to_string_lossy();

    let mut cmd = command(tool);
    // It runs in the images' folder, so only the video's own name — with its
    // `%` doubled — is in the pattern the frame number goes into.
    cmd.current_dir(&dir)
        .args(["-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1", "-i"])
        .arg(file_url(&std::path::absolute(video).unwrap_or_else(|_| video.to_path_buf())))
        // Its first real video track (not a cover picture), each frame once.
        .args(["-map", "0:V:0"])
        .args(each_once);
    // Square pixels, and the exact colours (a JPG's are BT.601, whatever the
    // video's were).
    let scale = format!(
        "scale=w=iw*sar:h=ih:in_color_matrix={}:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp",
        info.matrix()
    );
    match format {
        Format::Jpg => cmd
            .args(["-vf", &format!("{scale}:out_color_matrix=bt601,setsar=1,format=yuvj444p")])
            .args(["-c:v", "mjpeg", "-q:v", "2"]),
        Format::Png => cmd.args(["-vf", &format!("{scale},setsar=1,format=rgb24")]).args(["-c:v", "png"]),
    };
    cmd.arg(format!("file:{}_%06d.{}", stem.replace('%', "%%"), format.ext()));
    let child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_dir(&dir);
            return result(None, 0, Some(format!("Couldn't run ffmpeg: {e}")));
        }
    };

    // Its progress and its complaints, each read on a thread of its own: a
    // pipe nobody empties would hold it up.
    let (tx, progress) = mpsc::channel::<String>();
    let stdout = child.stdout.take().expect("piped");
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let mut stderr = child.stderr.take().expect("piped");
    let complaints = std::thread::spawn(move || {
        let mut said = Vec::new();
        let _ = stderr.read_to_end(&mut said);
        String::from_utf8_lossy(&said).into_owned()
    });

    let mut images = 0;
    let mut looked = Instant::now();
    let mut full = false;
    loop {
        match progress.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => match line.split_once('=') {
                Some(("frame", n)) => images = n.trim().parse().unwrap_or(images),
                Some(("out_time_us", t)) => {
                    let part = t.trim().parse::<f64>().ok().zip(info.secs.filter(|s| *s > 0.0));
                    on(images, part.map(|(t, secs)| (t / 1e6 / secs).clamp(0.0, 1.0) as f32));
                }
                _ => {}
            },
            Err(RecvTimeoutError::Timeout) => {}
            // It closed its output: it's done.
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if looked.elapsed() > Duration::from_secs(2) {
            looked = Instant::now();
            full = crate::train::runs::free_space(&dir).is_some_and(|free| free < KEEP_FREE / 2);
        }
        if full || cancel.load(Ordering::Relaxed) {
            stop(&mut child);
            break;
        }
    }
    let ended = child.wait();
    *said = complaints.join().unwrap_or_default();

    // What's there, not what it said: that's what the count is for.
    let images = std::fs::read_dir(&dir).map_or(0, |d| d.flatten().count() as u64);
    on(images, None);
    let problem = if full {
        Some(DRIVE_FULL.to_string())
    } else if cancel.load(Ordering::Relaxed) {
        Some("Stopped".to_string())
    } else if images == 0 {
        Some("Couldn't read this video".to_string())
    } else if !ended.is_ok_and(|s| s.success()) {
        Some(format!("Stopped part-way: {}", last_line(said)))
    } else {
        None
    };
    if images == 0 {
        // Only ever an empty folder.
        let _ = std::fs::remove_dir(&dir);
        return result(None, 0, problem);
    }
    result(Some(dir), images, problem)
}

/// Ask ffmpeg to finish the image it's on and end; end it if it won't.
fn stop(child: &mut Child) {
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(b"q");
    }
    let asked = Instant::now();
    while asked.elapsed() < Duration::from_secs(5) {
        if !matches!(child.try_wait(), Ok(None)) {
            return;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    let _ = child.kill();
}

/// The last thing ffmpeg complained about, without its "[h264 @ 0x…]".
fn last_line(said: &str) -> String {
    let line = said.lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or("no reason given");
    match line.split_once("] ") {
        Some((tag, rest)) if tag.starts_with('[') => rest.to_string(),
        _ => line.to_string(),
    }
}

/// A new folder next to `video`, named after it: "clip_frames", or
/// "clip_frames_2" when that's taken.
fn new_folder(video: &Path) -> std::io::Result<PathBuf> {
    let stem = video.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    // Windows drops a name's trailing spaces and dots.
    let stem = stem.trim_end_matches([' ', '.']);
    let mut n = 1;
    loop {
        let name = if n == 1 { format!("{stem}_frames") } else { format!("{stem}_frames_{n}") };
        let dir = video.with_file_name(name);
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && n < 1000 => n += 1,
            Err(e) => return Err(e),
        }
    }
}

/// `path` as ffmpeg takes one that may have anything in its name: without
/// the "file:", "a:b.mp4" would be the protocol "a".
fn file_url(path: &Path) -> std::ffi::OsString {
    let mut url = std::ffi::OsString::from("file:");
    url.push(path);
    url
}

/// ffmpeg, without a console window, giving way to the rest of the PC, and
/// gone when the app is.
fn command(tool: &Path) -> Command {
    #[allow(unused_mut)] // macOS adds nothing to it
    let mut cmd = Command::new(tool);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
        cmd.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
    }
    #[cfg(not(target_os = "macos"))]
    {
        crate::pixal3d::ensure_kill_on_exit_job();
        crate::pixal3d::kill_on_parent_exit(&mut cmd);
    }
    cmd
}

// ---------------------------------------------------------------------------
// ffmpeg itself
// ---------------------------------------------------------------------------

const TOOL: &str = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };

/// ffmpeg, wherever there is one: the app's own copy, one on the PATH (or
/// where Homebrew puts it, which an app started from the Dock doesn't have on
/// its PATH), or the one in Pixal3D's tools.
pub fn find_tool() -> Option<PathBuf> {
    let own = crate::tagger::models_root().join("ffmpeg");
    let path = std::env::var_os("PATH").unwrap_or_default();
    let brew = if cfg!(target_os = "macos") { &["/opt/homebrew/bin", "/usr/local/bin"][..] } else { &[] };
    let dirs = std::iter::once(own).chain(std::env::split_paths(&path)).chain(brew.iter().map(PathBuf::from));
    if let Some(tool) = dirs.map(|d| d.join(TOOL)).find(|p| p.is_file()) {
        return Some(tool);
    }
    let bins = crate::tagger::models_root().join("pixal3d/python/Lib/site-packages/imageio_ffmpeg/binaries");
    std::fs::read_dir(bins).ok()?.flatten().map(|e| e.path()).find(|p| {
        p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("ffmpeg") && n.ends_with(".exe"))
    })
}

/// How big ffmpeg's download is here, in MB. `None`: there's none for this
/// system.
pub fn tool_mb() -> Option<u32> {
    package().map(|p| p.2)
}

/// The imageio-ffmpeg 0.8.2 package for this system: where, its SHA-256 and
/// its size in MB. `None`: there's none for it.
fn package() -> Option<(&'static str, &'static str, u32)> {
    if cfg!(all(windows, target_arch = "x86_64")) {
        Some((
            "https://files.pythonhosted.org/packages/d9/07/73b19acba7237928a8199c5526d9370b842bf51db457c4cbe835d7d2b9cd/imageio_ffmpeg-0.8.2-py3-none-win_amd64.whl",
            "c5d528e1daa9c17c71d7a600c31e1a0983ca739a20dd014159b2b7431b0b1ea7",
            39,
        ))
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        Some((
            "https://files.pythonhosted.org/packages/5d/14/3b70aad546d18016d41ab45f41046ea0ab857a9b353fdf12f3f07a7a6f15/imageio_ffmpeg-0.8.2-py3-none-manylinux_2_28_x86_64.whl",
            "4749aa8d7c46c0c194373e97d0dba0b8cee66cd1c4fcea84a91ac37d46f79dc1",
            68,
        ))
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Some((
            "https://files.pythonhosted.org/packages/dc/4d/6dd3d55215c69761ffcdd5042ac761cc8b70f2777f363e0e7850336523d0/imageio_ffmpeg-0.8.2-py3-none-macosx_12_0_arm64.whl",
            "113f7c0b6ea4bbc67005ddb0d8b63ed27a35b01c13c79ea9c459442f627aa4f3",
            23,
        ))
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        Some((
            "https://files.pythonhosted.org/packages/9a/ba/3fec33193ac1ac28eb1a096d753955fa1db6cb09affc9eb935f3f6abbb2f/imageio_ffmpeg-0.8.2-py3-none-macosx_10_13_x86_64.whl",
            "f9cbd6416cf0238f0e94167d91b3326b22d4588eeae1fd788c2e7cac9fc0c7c5",
            27,
        ))
    } else {
        None
    }
}

/// Download ffmpeg into the app's own tools, checked against the package's
/// known hash before anything in it is unpacked. `on` hears the percentage.
fn get_tool(cancel: &AtomicBool, on: &mut dyn FnMut(u32)) -> Result<PathBuf, String> {
    get_tool_into(&crate::tagger::models_root().join("ffmpeg"), cancel, on)
}

fn get_tool_into(dir: &Path, cancel: &AtomicBool, on: &mut dyn FnMut(u32)) -> Result<PathBuf, String> {
    let (url, sha, _) = package().ok_or("This needs ffmpeg. Install it, then try again.")?;
    let why = |e: &dyn std::fmt::Display| format!("Couldn't get ffmpeg: {e}");
    std::fs::create_dir_all(dir).map_err(|e| why(&e))?;
    let wheel = dir.join("ffmpeg.whl");
    let mut last = None;
    crate::net::download(url, &wheel, "", &mut |note| {
        if let crate::net::Note::Progress { got, total } = note
            && total > 0
        {
            let pct = (got * 100 / total) as u32;
            if last.replace(pct) != Some(pct) {
                on(pct);
            }
        }
    })
    .map_err(|e| why(&e))?;
    let unpacked = unpack(&wheel, sha, dir);
    let _ = std::fs::remove_file(&wheel);
    let tool = unpacked.map_err(|e| why(&e))?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Stopped.".to_string());
    }
    Ok(tool)
}

/// ffmpeg out of the package at `wheel` (a zip) into `dir`.
fn unpack(wheel: &Path, sha: &str, dir: &Path) -> Result<PathBuf, String> {
    if crate::scan::sha256_file(wheel).as_deref() != Some(sha) {
        return Err("the download isn't what it should be. Try again.".to_string());
    }
    let file = std::fs::File::open(wheel).map_err(|e| e.to_string())?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
    let at = (0..zip.len())
        .find(|&i| {
            let entry = zip.by_index(i);
            entry.is_ok_and(|f| f.name().is_ok_and(|n| n.starts_with("imageio_ffmpeg/binaries/ffmpeg")))
        })
        .ok_or("it isn't in the package")?;
    let tool = dir.join(TOOL);
    // Under another name until it's whole: a half-written one would count as
    // installed.
    let part = crate::net::part_path(&tool);
    let mut from = zip.by_index(at).map_err(|e| e.to_string())?;
    let mut to = std::fs::File::create(&part).map_err(|e| e.to_string())?;
    std::io::copy(&mut from, &mut to).map_err(|e| e.to_string())?;
    drop(to);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&part, std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
    }
    std::fs::rename(&part, &tool).map_err(|e| e.to_string())?;
    Ok(tool)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("clarity_frames_test_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reads_what_ffmpeg_says_of_a_video() {
        let said = "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'x.mp4':\n  \
            Duration: 00:24:00.03, start: 0.000000, bitrate: 1174 kb/s\n  \
            Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709, progressive), \
            1920x1080 [SAR 1:1 DAR 16:9], 1120 kb/s, 23.98 fps, 23.98 tbr, 24k tbn (default)\n";
        let info = parse_info(said).unwrap();
        assert_eq!((info.w, info.h, info.tagged), (1920, 1080, true));
        assert_eq!((info.secs, info.fps), (Some(1440.03), Some(23.98)));
        assert_eq!(info.frames(), Some(34_532));
        assert_eq!(info.matrix(), "auto");

        // Nothing on its colours: what players take it for, by its size. The
        // codec's "0x31637661" isn't a size, and neither is a cover picture's.
        let plain = "  Duration: N/A, start: 0.0\n  Stream #0:0: Video: mjpeg, yuvj420p, 500x500 (attached pic)\n  \
            Stream #0:1: Video: vp9 (Profile 0) (vp09 / 0x39307076), yuv420p(tv, progressive), 322x242, SAR 1:1 DAR 161:121, 25 fps, 1k tbn";
        let info = parse_info(plain).unwrap();
        assert_eq!((info.w, info.h, info.secs, info.fps), (322, 242, None, Some(25.0)));
        assert_eq!((info.frames(), info.matrix()), (None, "bt601"));
        assert_eq!(Info { w: 1280, h: 536, secs: None, fps: None, tagged: false }.matrix(), "bt709");

        assert_eq!(parse_info("junk.mp4: Invalid data found when processing input"), None);
        assert_eq!(parse_info("  Stream #0:0: Audio: aac, 44100 Hz, stereo"), None);
    }

    #[test]
    fn a_folder_is_never_reused() {
        let dir = scratch("folder");
        let video = dir.join("my clip.mp4");
        assert_eq!(new_folder(&video).unwrap(), dir.join("my clip_frames"));
        assert_eq!(new_folder(&video).unwrap(), dir.join("my clip_frames_2"));
        assert_eq!(new_folder(&dir.join("wait... .mp4")).unwrap(), dir.join("wait_frames"));
        assert!(new_folder(&dir.join("gone/x.mp4")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sizes_and_reasons_in_words() {
        assert_eq!(size(10), "1 MB");
        assert_eq!(size(340_000_000), "340 MB");
        assert_eq!(size(2_500_000_000), "2.5 GB");
        assert_eq!(size(14_200_000_000), "14 GB");
        assert_eq!(last_line("one\n[h264 @ 0000021ca76f6040] missing picture\n\n"), "missing picture");
        assert_eq!(last_line(""), "no reason given");
    }

    /// Real videos through the ffmpeg at `FRAMES_FFMPEG`: made with a known
    /// number of frames, every one of them has to come out, in order.
    #[test]
    #[ignore = "needs ffmpeg"]
    fn every_frame_comes_out() {
        let tool = PathBuf::from(std::env::var("FRAMES_FFMPEG").expect("FRAMES_FFMPEG"));
        let dir = scratch("real");
        let make = |name: &str, args: &[&str]| {
            let path = dir.join(name);
            let ok = command(&tool).args(["-y", "-loglevel", "error"]).args(args).arg(&path).status().unwrap();
            assert!(ok.success(), "{name}");
            path
        };
        let grey = "nullsrc=size=320x180:rate=30:duration=2,geq=lum='16+N*3':cb=128:cr=128";
        let vfr = "nullsrc=size=320x180:rate=30:duration=2,geq=lum='16+N*3':cb=128:cr=128,select='lt(n,10)+not(mod(n,5))'";
        let clips = [
            // Frames that wait for later ones, a varying rate, a name with
            // everything in it, ten bits, no colour below the rest.
            (make("b frames.mp4", &["-f", "lavfi", "-i", grey, "-c:v", "libx264", "-bf", "3"]), 60),
            (make("varying.mp4", &["-f", "lavfi", "-i", vfr, "-fps_mode", "vfr", "-c:v", "libx264"]), 20),
            (make("100% %06d & 'ok' é.webm", &["-f", "lavfi", "-i", grey, "-c:v", "libvpx-vp9", "-b:v", "1M"]), 60),
            (make("ten.mkv", &["-f", "lavfi", "-i", grey, "-c:v", "libx265", "-pix_fmt", "yuv420p10le"]), 60),
        ];
        let off = AtomicBool::new(false);
        for (video, frames) in &clips {
            for format in [Format::Jpg, Format::Png] {
                let info = probe(&tool, video).unwrap();
                let mut last = (0, None);
                let got = extract(&tool, video, &info, format, &off, &mut |n, part| last = (n, part));
                assert_eq!((got.images, &got.problem), (*frames, &None), "{}", video.display());
                assert_eq!(last.0, *frames);
                // Each lighter than the one before: all there, in order.
                let mut files: Vec<_> = std::fs::read_dir(got.dir.unwrap()).unwrap().flatten().map(|e| e.path()).collect();
                files.sort();
                let light: Vec<u8> = files.iter().map(|f| image::open(f).unwrap().to_luma8().get_pixel(160, 90)[0]).collect();
                assert!(light.windows(2).all(|w| w[0] < w[1]), "{}: {light:?}", video.display());
            }
        }

        // Turned on its side, as phones save them; pixels that aren't square.
        let flat = make("flat.mp4", &["-f", "lavfi", "-i", "testsrc=size=320x180:rate=10:duration=1", "-c:v", "libx264"]);
        let turned = dir.join("turned.mp4");
        let turn = command(&tool).args(["-y", "-loglevel", "error", "-display_rotation", "90", "-i"]).arg(&flat).args(["-c", "copy"]).arg(&turned).status();
        assert!(turn.unwrap().success());
        let wide = make("wide.mp4", &["-f", "lavfi", "-i", "testsrc=size=320x180:rate=10:duration=1,setsar=2", "-c:v", "libx264"]);
        for (video, size) in [(turned, (180, 320)), (wide, (640, 180))] {
            let got = extract(&tool, &video, &probe(&tool, &video).unwrap(), Format::Jpg, &off, &mut |_, _| {});
            let first = std::fs::read_dir(got.dir.unwrap()).unwrap().flatten().next().unwrap().path();
            assert_eq!((got.images, image::image_dimensions(first).unwrap()), (10, size));
        }

        // The colours: red as it was, from a video that says how it was made
        // and from an HD one that doesn't. (The wrong matrix is 13 or more
        // out; a JPG's own rounding, up to 4.)
        for (name, src, tags) in [
            ("said.mp4", "color=0xC83232:size=320x180:rate=5:duration=1", &["-colorspace", "bt709"][..]),
            ("unsaid.mp4", "color=0xC83232:size=1280x720:rate=5:duration=1", &[]),
        ] {
            let mut args = vec!["-f", "lavfi", "-i", src, "-vf", "scale=out_color_matrix=bt709,format=yuv420p", "-c:v", "libx264"];
            args.extend(tags);
            let video = make(name, &args);
            for format in [Format::Jpg, Format::Png] {
                let got = extract(&tool, &video, &probe(&tool, &video).unwrap(), format, &off, &mut |_, _| {});
                let first = std::fs::read_dir(got.dir.unwrap()).unwrap().flatten().next().unwrap().path();
                let px = *image::open(first).unwrap().to_rgb8().get_pixel(50, 50);
                let near = px.0.iter().zip([0xC8u8, 0x32, 0x32]).all(|(a, b)| a.abs_diff(b) <= 5);
                assert!(near, "{name} {format:?}: {px:?}");
            }
        }

        // Not a video: nothing left behind.
        let junk = dir.join("junk.mp4");
        std::fs::write(&junk, b"not a video").unwrap();
        assert!(probe(&tool, &junk).is_err());

        // Stopped part-way: what's there is whole, and stays.
        let long = make("long.mp4", &["-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=60:duration=20", "-c:v", "libx264", "-preset", "ultrafast"]);
        let cancel = AtomicBool::new(false);
        let info = probe(&tool, &long).unwrap();
        let got = extract(&tool, &long, &info, Format::Png, &cancel, &mut |n, _| {
            if n > 0 {
                cancel.store(true, Ordering::Relaxed);
            }
        });
        assert_eq!(got.problem.as_deref(), Some("Stopped"));
        assert!(got.images > 0 && got.images < 1200, "{}", got.images);
        for f in std::fs::read_dir(got.dir.unwrap()).unwrap().flatten() {
            image::open(f.path()).unwrap();
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// ffmpeg from where the app gets it, and that it runs.
    #[test]
    #[ignore = "downloads about 40 MB"]
    fn gets_ffmpeg() {
        let dir = scratch("tool");
        let mut said = vec![];
        let tool = get_tool_into(&dir, &AtomicBool::new(false), &mut |p| said.push(p)).unwrap();
        assert_eq!(said.last(), Some(&100));
        let out = command(&tool).arg("-version").output().unwrap();
        println!("{} {}", tool.display(), String::from_utf8_lossy(&out.stdout).lines().next().unwrap());
        assert!(out.status.success());
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left, [TOOL], "only ffmpeg is left");
        // A download that isn't the known one is refused.
        std::fs::write(dir.join("bad.whl"), b"PK").unwrap();
        assert!(unpack(&dir.join("bad.whl"), "00", &dir).is_err());
        println!("kept at {}", dir.display());
    }
}
