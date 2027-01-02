//! Pixal3D over Link: a run on a connected PC (the only way on a computer
//! without an NVIDIA card, a Mac above all), and serving another PC's run here.
//!
//! The picture and the settings go over; the log comes back line by line, and
//! then the finished GLB. Nothing of it stays on the PC that made it.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};

use eframe::egui;
use serde_json::{Value, json};

use super::{Installed, RunSettings, RunnerMsg, base_dir, installed, run_here};
use crate::link::{BlobSrc, CallEvent, Incoming, Make, Peer};

/// Where a run goes.
#[derive(Clone, PartialEq, Debug)]
pub(super) enum Place {
    /// This PC, which the setup got that far on.
    Here(Installed),
    /// A Link host, and whether it has Pixal3D set up.
    Host { name: String, ready: bool },
    /// Nowhere: this computer can't run it, and has no host to. What is
    /// missing for one.
    Nowhere(String),
}

impl Place {
    /// A run can start there.
    pub fn ready(&self) -> bool {
        matches!(self, Place::Here(Installed::Yes) | Place::Host { ready: true, .. })
    }

    /// Why it can't, for the button that would start it.
    pub fn why_not(&self) -> String {
        match self {
            Place::Here(_) => "Run Setup Requirements first".to_string(),
            Place::Host { name, .. } => format!("Pixal3D isn't set up on {name}"),
            Place::Nowhere(missing) => missing.clone(),
        }
    }
}

/// Where a run would go now. (A host that hasn't set Pixal3D up doesn't take
/// this PC's place, where this PC could do it.)
pub(super) fn place() -> Place {
    #[cfg(test)]
    if let Some(place) = PLACE_FOR_TEST.with_borrow(Clone::clone) {
        return place;
    }
    let here = crate::link::runs_here();
    match crate::link::remote_3d() {
        Some((_, name, ready)) if ready || !here => Place::Host { name, ready },
        _ if here => Place::Here(installed()),
        _ => Place::Nowhere(crate::link::missing(Make::Models3D)),
    }
}

#[cfg(test)]
thread_local! {
    /// What [`place`] answers in a test that sets it.
    pub(super) static PLACE_FOR_TEST: std::cell::RefCell<Option<Place>> = const { std::cell::RefCell::new(None) };
}

/// Run on `host`: `image` goes there, its log comes back to `tx`, and the
/// model is saved as `out`. False when none was made.
pub(super) fn run_on_host(
    peer: &Arc<Peer>,
    host: &str,
    image: &Path,
    settings: &RunSettings,
    out: &Path,
    tx: &mpsc::Sender<RunnerMsg>,
    ctx: &egui::Context,
) -> bool {
    let say = |msg: RunnerMsg| {
        let _ = tx.send(msg);
        ctx.request_repaint();
    };
    let result = send_run(peer, host, image, settings, out, &say);
    match &result {
        Ok(true) => say(RunnerMsg::Status("3D generated".into())),
        Ok(false) => say(RunnerMsg::Status("Generation failed — see log".into())),
        Err(why) => {
            say(RunnerMsg::Line(format!("ERROR: {why}")));
            say(RunnerMsg::Status("Generation failed — see log".into()));
        }
    }
    result.unwrap_or(false)
}

/// See [`run_on_host`]. `Ok`: whether a model came back.
fn send_run(
    peer: &Arc<Peer>,
    host: &str,
    image: &Path,
    settings: &RunSettings,
    out: &Path,
    say: &dyn Fn(RunnerMsg),
) -> Result<bool, String> {
    let name = image.file_name().map_or_else(|| "picture.png".to_string(), |n| n.to_string_lossy().into_owned());
    // (A picture inside an opened zip has no file of its own.)
    let picture = if crate::archive::is_entry(image) {
        let data = crate::archive::read(image).map_err(|e| format!("couldn't read the picture: {e}"))?;
        BlobSrc::Bytes { name, data }
    } else {
        BlobSrc::File { name, path: image.to_path_buf() }
    };
    say(RunnerMsg::Line(format!("== Generating 3D on {host}")));
    let body = json!({ "settings": settings });
    let mut call = peer
        .call("3d.run", body, vec![picture], &crate::link::temp_dir())
        .map_err(|e| format!("{host}: {e}"))?;
    let mut saved = false;
    let mut failed = None;
    let done = crate::link::finish_call(&mut call, &|| false, &mut |event| match event {
        CallEvent::Event(v) => {
            if let Some(line) = v.get("line").and_then(Value::as_str) {
                say(RunnerMsg::Line(line.to_string()));
            }
        }
        CallEvent::Blob { path, .. } => {
            let kept = out
                .parent()
                .map_or(Ok(()), std::fs::create_dir_all)
                .and_then(|()| crate::move_file(&path, out));
            match kept {
                Ok(()) => {
                    say(RunnerMsg::Line(format!("== Done. GLB saved to {}", out.display())));
                    say(RunnerMsg::Output(out.to_path_buf()));
                    saved = true;
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&path);
                    failed = Some(format!("couldn't save the model: {e}"));
                }
            }
        }
        _ => {}
    });
    done.map_err(|e| format!("{host}: {e}"))?;
    failed.map_or(Ok(saved), Err)
}

/// Host side: make another PC's 3D model on this PC's graphics card, sending
/// it the log as it comes and then the model.
pub(crate) fn remote_run(call: &Incoming, ctx: &egui::Context) -> Result<Value, String> {
    if installed() != Installed::Yes {
        return Err("Pixal3D isn't set up on this PC: run its Setup Requirements there first.".into());
    }
    let settings = settings_in(&call.body)?;
    let Some((name, picture)) = call.blobs.first() else { return Err("The picture didn't arrive".into()) };
    // What has the graphics card now: a job is waited out by whoever asked, and
    // what only sits there makes room (it comes back when it's next used).
    if crate::train::krea2::training_in_progress() {
        return Err("This PC is training a LoRA right now — try again when it finishes.".into());
    }
    if crate::generate::server_busy_if_ours() {
        return Err("This PC is making a picture or video right now — try again when it finishes.".into());
    }
    let say = |line: String| {
        call.event(json!({ "line": line }));
    };
    if !cfg!(test) {
        if crate::llm::worker_loaded() {
            say("== Unloading the chat model to free the graphics card…".into());
            crate::llm::release_shared_worker();
            crate::llm::wait_for_retired(std::time::Duration::from_secs(60));
        }
        crate::generate::stop_server_if_ours();
    }

    let dir = JobDir(crate::link::job_dir("3d"));
    std::fs::create_dir_all(&dir.0).map_err(|e| e.to_string())?;
    let ext = Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| e.len() <= 5 && e.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or("png")
        .to_ascii_lowercase();
    let image = dir.0.join(format!("picture.{ext}"));
    std::fs::rename(picture, &image).map_err(|e| e.to_string())?;
    let out = dir.0.join("model.glb");

    let (tx, rx) = mpsc::channel();
    let cancel: Arc<AtomicBool> = call.cancel_flag();
    let runner = {
        let (ctx, out) = (ctx.clone(), out.clone());
        std::thread::Builder::new()
            .name("link-3d".into())
            .spawn(move || run_here(&image, &settings, &out, "", &tx, &ctx, &cancel))
            .map_err(|e| e.to_string())?
    };
    // (Where this PC keeps things is nothing to the other one.)
    let folders = [&dir.0, &base_dir()].map(|dir| dir.to_string_lossy().into_owned());
    // (It ends when the run lets go of its end.)
    for msg in rx {
        if let RunnerMsg::Line(line) = msg {
            say(folders.iter().fold(line, |line, folder| line.replace(folder, "…")));
        }
    }
    let ok = runner.join().unwrap_or(false);
    if ok {
        call.blob("model.glb", &out).map_err(|e| format!("Sending the model failed: {e}"))?;
    }
    Ok(json!({ "ok": ok }))
}

/// The settings a job came with.
fn settings_in(body: &Value) -> Result<RunSettings, String> {
    let settings = body.get("settings").cloned().and_then(|v| serde_json::from_value::<RunSettings>(v).ok());
    settings.ok_or("Bad 3D job")?.in_range()
}

/// A run of `image` on `host` as the view starts it, for Link's tests: whether
/// it went, and what the log said.
#[cfg(test)]
pub(crate) fn run_for_test(peer: &Arc<Peer>, image: &Path, out: &Path) -> (bool, Vec<String>) {
    let (tx, rx) = mpsc::channel();
    let settings = RunSettings { seed: 7, ..Default::default() };
    let ok = run_on_host(peer, "HOST", image, &settings, out, &tx, &egui::Context::default());
    drop(tx);
    let lines = rx.into_iter().filter_map(|m| if let RunnerMsg::Line(l) = m { Some(l) } else { None }).collect();
    (ok, lines)
}

/// What a host makes of a job's settings, for the same tests.
#[cfg(test)]
pub(crate) fn seed_for_test(body: &Value) -> Result<i64, String> {
    settings_in(body).map(|s| s.seed)
}

/// A job's folder, gone when the job is over, however it ended.
struct JobDir(PathBuf);

impl Drop for JobDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
