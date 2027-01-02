//! A LoRA of this computer's, sent to the PC connected through Link: what's
//! generated there can only use the LoRAs that PC has. (A Mac's own could be
//! used nowhere else.) A notification says how it's getting on
//! ([`crate::notice`]).
//!
//! The host takes a whole .safetensors file under a plain name into ComfyUI's
//! LoRAs folder, and never puts one in another's place.

use super::*;
use crate::link::{BlobSrc, Incoming, Make, Peer};
use crate::notice::{self, Look};

/// The largest LoRA that's sent.
const MAX: u64 = 4_000_000_000;
/// Disk space left free beside it.
const SPARE: u64 = 1_000_000_000;

/// Where ComfyUI has its LoRAs.
pub(super) fn loras_dir() -> PathBuf {
    comfy_base().join("ComfyUI").join("models").join("loras")
}

/// The uploads under way or waiting their turn, each with what calls it off.
static GOING: Mutex<Vec<(String, Arc<AtomicBool>)>> = Mutex::new(Vec::new());

/// `file` is being uploaded, or waits to be.
pub(super) fn going(file: &str) -> bool {
    GOING.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|(f, _)| f == file)
}

/// Call `file`'s upload off.
pub(super) fn stop(file: &str) {
    for (_, stop) in GOING.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|(f, _)| f == file) {
        stop.store(true, Ordering::SeqCst);
    }
}

fn key(file: &str) -> String {
    format!("lora_upload:{file}")
}

/// Send this computer's LoRA `file` to the PC that `make`s things for it, or
/// say what's missing for that.
pub(super) fn start(file: &str, make: Make, ctx: &egui::Context) {
    if going(file) {
        return;
    }
    let refuse = |why: String| failed(ctx, file, why);
    let Some((peer, host)) = crate::link::remote_gen(make == Make::Video) else {
        return refuse(crate::link::missing(make));
    };
    if !crate::link::takes_loras(&peer) {
        return refuse(format!(
            "{host} doesn't take LoRAs. Turn on \"LoRA uploads\" in Settings → Link on that PC, or update the app there."
        ));
    }
    let pictures = crate::link::host_cache_dir(&peer.key).join("lora_thumbs");
    let (file, path, ctx) = (file.to_string(), loras_dir().join(file), ctx.clone());
    upload(peer, host, file, path, pictures, ctx);
}

fn failed(ctx: &egui::Context, file: &str, why: String) {
    notice::put(ctx, &key(file), format!("Couldn't upload {}", stem(file)), why, Look::Failed);
}

/// A LoRA's name: its file's without the ending.
fn stem(file: &str) -> &str {
    file.trim_end_matches(".safetensors")
}

/// Send `path` to `host` as `file`, after the ones asked for before it, saying
/// how it goes. Its picture goes into `pictures`, the host's LoRAs' here.
fn upload(peer: Arc<Peer>, host: String, file: String, path: PathBuf, pictures: PathBuf, ctx: egui::Context) {
    /// One at a time: they'd only slow each other down.
    static TURN: Mutex<()> = Mutex::new(());
    /// Gone from the list when it's over, however that came.
    struct Going(String);
    impl Drop for Going {
        fn drop(&mut self) {
            GOING.lock().unwrap_or_else(|e| e.into_inner()).retain(|(f, _)| *f != self.0);
        }
    }

    let stop = Arc::new(AtomicBool::new(false));
    GOING.lock().unwrap_or_else(|e| e.into_inner()).push((file.clone(), stop.clone()));
    let title = format!("Uploading {}", stem(&file));
    notice::put(&ctx, &key(&file), title.clone(), "Waiting for the one before it…".into(), Look::Waiting);
    std::thread::spawn(move || {
        let going = Going(file.clone());
        let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let sent = Arc::new(AtomicU64::new(0));
        let total = std::fs::metadata(&path).map_or(0, |m| m.len());
        let look = Look::Sending { sent: sent.clone(), total };
        notice::put(&ctx, &key(&file), title, format!("Finishing up on {host}…"), look);
        let result = send(&peer, &file, &path, &sent, &stop);
        drop(turn);
        drop(going);
        match result {
            Ok(()) => {
                keep_picture(&file, &pictures);
                refetch_catalog();
                let note = format!("{} is on {host}, ready to use", stem(&file));
                notice::put(&ctx, &key(&file), "Uploaded".into(), note, Look::Done);
            }
            Err(_) if stop.load(Ordering::SeqCst) => notice::take_away(&ctx, &key(&file)),
            Err(why) => failed(&ctx, &file, why),
        }
    });
}

/// Send the LoRA at `path` to the host as `file`: `sent` counts its bytes as
/// they go, and `stop` calls it off.
pub(crate) fn send(
    peer: &Arc<Peer>,
    file: &str,
    path: &Path,
    sent: &Arc<AtomicU64>,
    stop: &Arc<AtomicBool>,
) -> Result<(), String> {
    whole(path)?;
    let lora = BlobSrc::Watched {
        name: file.to_string(),
        path: path.to_path_buf(),
        sent: sent.clone(),
        stop: stop.clone(),
    };
    let mut call = peer.call("gen.lora_put", serde_json::json!({}), vec![lora], &crate::link::temp_dir())?;
    crate::link::finish_call(&mut call, &|| stop.load(Ordering::SeqCst), &mut |_| {}).map(|_| ())
}

/// The picture this computer has of `file` goes with it: the one its tile has
/// among the host's.
fn keep_picture(file: &str, to: &Path) {
    let from = local_lora_thumbs_dir();
    let _ = std::fs::create_dir_all(to);
    for ext in ["img", "gif"] {
        let name = format!("{}.{ext}", stem(file));
        if from.join(&name).exists() && !to.join(&name).exists() {
            let _ = std::fs::copy(from.join(&name), to.join(&name));
        }
    }
}

/// Is all of a .safetensors file there? (One whose download broke off isn't,
/// and is no use to anyone.)
fn whole(path: &Path) -> Result<(), String> {
    let broken = "That file isn't a whole LoRA (.safetensors): its download may not have finished.";
    let bytes = std::fs::metadata(path).map_err(|e| format!("Couldn't read the file: {e}"))?.len();
    let header = read_safetensors_header(path).ok_or(broken)?;
    let mut len = [0u8; 8];
    std::fs::File::open(path)
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut len))
        .map_err(|e| format!("Couldn't read the file: {e}"))?;
    let data = bytes.saturating_sub(8).saturating_sub(u64::from_le_bytes(len));
    let tensors = header.as_object().ok_or(broken)?.iter().filter(|(name, _)| *name != "__metadata__");
    let ends: Option<Vec<u64>> = tensors.map(|(_, t)| t["data_offsets"][1].as_u64()).collect();
    match ends {
        Some(ends) if !ends.is_empty() && ends.iter().all(|end| *end <= data) => Ok(()),
        _ => Err(broken.to_string()),
    }
}

/// Host side: can a LoRA called `name`, of `size` bytes, be put here? Asked
/// before it's sent.
pub(crate) fn remote_lora_room(name: &str, size: u64) -> Result<(), String> {
    if !is_installed() {
        return Err("That PC hasn't set up generation yet: run Setup Requirements there first.".into());
    }
    let dir = loras_dir();
    room_in(&dir, name, size)?;
    // (It arrives in the temp folder, which may be on another drive.)
    for place in [dir, crate::link::temp_dir()] {
        crate::train::runs::check_free_space(&place, size.saturating_add(SPARE), "this LoRA")
            .map_err(|why| format!("On that PC: {why}"))?;
    }
    Ok(())
}

/// Host side: put the LoRA that came with `call` with this PC's own.
pub(crate) fn remote_take_lora(call: &Incoming) -> Result<serde_json::Value, String> {
    let (name, path) = call.blobs.first().ok_or("The LoRA didn't arrive")?;
    take_in(&loras_dir(), name, path)?;
    Ok(serde_json::json!({ "ok": true }))
}

/// May `name` be put in `dir`: a plain .safetensors name nothing there has
/// (however it's written), and not too large?
pub(crate) fn room_in(dir: &Path, name: &str, size: u64) -> Result<(), String> {
    if !crate::link::is_plain_name(name) || !name.to_ascii_lowercase().ends_with(".safetensors") {
        return Err("That isn't a LoRA file (.safetensors)".into());
    }
    if size > MAX {
        return Err(format!("It's too large to send ({} at most)", crate::link::human_size(MAX)));
    }
    let there = std::fs::read_dir(dir).into_iter().flatten().flatten();
    if there.into_iter().any(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case(name)) {
        return Err(format!("That PC already has a LoRA called {}", stem(name)));
    }
    Ok(())
}

/// Move the file at `from` into `dir` as `name`.
pub(crate) fn take_in(dir: &Path, name: &str, from: &Path) -> Result<(), String> {
    /// (Two devices can send the same name at once.)
    static ONE: Mutex<()> = Mutex::new(());
    whole(from)?;
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    room_in(dir, name, 0)?;
    std::fs::create_dir_all(dir)
        .and_then(|()| crate::move_file(from, &dir.join(name)))
        .map_err(|e| format!("That PC couldn't save it: {e}"))
}

/// A small .safetensors file with one tensor of `n` bytes, for the tests.
#[cfg(test)]
pub(crate) fn lora_bytes(n: usize) -> Vec<u8> {
    let header = format!(
        r#"{{"__metadata__":{{"ss_base_model_version":"flux1"}},"lora_unet_a.lora_down.weight":{{"dtype":"U8","shape":[{n}],"data_offsets":[0,{n}]}}}}"#
    );
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header.as_bytes());
    out.extend((0..n).map(|i| (i % 251) as u8));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("clarity_lora_upload_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The list has the host's, then what only this computer has.
    #[test]
    fn this_computers_own_come_after_the_hosts() {
        let theirs = [("Cat.safetensors".to_string(), LoraBase::Flux), ("dog.safetensors".to_string(), LoraBase::Sdxl)];
        let own = vec!["cat.safetensors".to_string(), "bird.safetensors".to_string()];
        assert_eq!(
            with_own(&theirs, own),
            [
                ("Cat.safetensors".to_string(), Some(LoraBase::Flux), false),
                ("dog.safetensors".to_string(), Some(LoraBase::Sdxl), false),
                ("bird.safetensors".to_string(), None, true),
            ]
        );
    }

    /// A whole file is taken in under its name; a broken-off one isn't, nor
    /// one under a name that's taken or that isn't one.
    #[test]
    fn a_lora_is_taken_in_and_never_over_another() {
        let dir = scratch("take");
        let loras = dir.join("loras");
        let file = |name: &str, bytes: &[u8]| {
            let path = dir.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let good = lora_bytes(4096);
        take_in(&loras, "cat.safetensors", &file("a", &good)).unwrap();
        assert_eq!(std::fs::read(loras.join("cat.safetensors")).unwrap(), good);
        assert!(!dir.join("a").exists());

        let other = lora_bytes(8);
        let why = take_in(&loras, "CAT.safetensors", &file("b", &other)).unwrap_err();
        assert!(why.contains("already has a LoRA called CAT"), "{why}");
        assert_eq!(std::fs::read(loras.join("cat.safetensors")).unwrap(), good);

        for (name, bytes) in [("cut", &good[..good.len() - 1]), ("no header", &good[..6]), ("text", b"not a LoRA at all")] {
            let why = take_in(&loras, "dog.safetensors", &file("c", bytes)).unwrap_err();
            assert!(why.contains("isn't a whole LoRA"), "{name}: {why}");
        }
        for name in ["../dog.safetensors", "a/dog.safetensors", "c:dog.safetensors", "dog.exe", ".safetensors", ""] {
            assert!(take_in(&loras, name, &file("d", &good)).is_err(), "{name:?} was taken");
        }
        assert!(room_in(&loras, "dog.safetensors", MAX).is_ok());
        assert!(room_in(&loras, "dog.safetensors", MAX + 1).unwrap_err().contains("4.0 GB at most"));
        assert_eq!(std::fs::read_dir(&loras).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
