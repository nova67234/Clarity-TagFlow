//! Depth control (Krea 2): a new picture with the pose, the shapes and the
//! camera of one the user chose, and the look the prompt asks for.
//!
//! The chosen picture's depth is read on this PC, with the model Spatial
//! Scene uses, and goes to ComfyUI as a map of the new picture's size: near
//! is white, far is black. There the app's own node puts the map beside the
//! picture being made, with a control file trained for that. The node is a
//! file the app keeps in ComfyUI's custom_nodes folder; the control file is a
//! download, asked for in the Depth bar's menu (`image_view::depth`).

use super::*;
use crate::depth::{DepthEstimator, DepthMap};
use crate::zoom::DEPTH_FOLDER;
use image::{GrayImage, RgbImage, RgbaImage};

/// The control file, as it's called in ComfyUI's `models/controlnet`. (Not
/// with the LoRAs, though most of it is one: picked there it would only
/// spoil pictures.)
pub(super) const CONTROL: &str = "krea2_depth_control.safetensors";
/// (This very version of it: the node is written for what's in the file.)
const CONTROL_URL: &str = "https://huggingface.co/Patil/Krea-2-depth-controlnet/resolve/21889413aa7282a6e78bd510247cceccad034b24/depth-control-lora.safetensors";
/// The downloads' sizes: the control file's, and the depth model's.
const CONTROL_MB: u32 = 862;
const MODEL_MB: u32 = 390;

/// The app's node, its file in `custom_nodes`, and what's in that.
pub(super) const NODE: &str = "ClarityKrea2Depth";
const NODE_FILE: &str = "clarity_krea2_depth.py";
const NODE_CODE: &str = include_str!("clarity_krea2_depth.py");

/// How much of it is set: the trained amount, and what the slider goes to.
/// (Over it the new picture keeps closer to the map, and looks worse for it.)
pub(super) const STRENGTH: f32 = 1.0;
pub(super) const STRENGTH_MAX: f32 = 1.5;

/// What a picture follows.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Depth {
    pub picture: PathBuf,
    pub strength: f32,
    /// `picture` is a depth map already: the one a picture was made with,
    /// when that one is made again.
    pub is_map: bool,
}

/// The same as it travels over Link, after which its picture does.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub(super) struct WireDepth {
    pub name: String,
    pub strength: f32,
    #[serde(default)]
    pub is_map: bool,
}

/// Whether the view could follow a picture's depth now.
#[derive(Debug, PartialEq)]
pub(super) enum Ready {
    Yes,
    /// Once this many megabytes are downloaded.
    Download(u32),
    No(String),
}

fn control_file() -> PathBuf {
    comfy_base().join("ComfyUI").join("models").join("controlnet").join(CONTROL)
}

/// The maps ComfyUI has been sent, by name.
pub(super) fn sent_map(name: &str) -> PathBuf {
    comfy_base().join("ComfyUI").join("input").join(name)
}

/// The megabytes this PC has still to download for it (`None`: it has
/// everything).
pub(super) fn to_download() -> Option<u32> {
    #[cfg(test)]
    if let Some(missing) = TO_DOWNLOAD_FOR_TEST.get() {
        return missing;
    }
    let control = if control_file().is_file() { 0 } else { CONTROL_MB };
    let model = if crate::tagger::resolve(DEPTH_FOLDER, "model.onnx").is_some() { 0 } else { MODEL_MB };
    Some(control + model).filter(|mb| *mb > 0)
}

#[cfg(test)]
thread_local! {
    /// What [`to_download`] answers in a test that sets it, whatever the
    /// machine running the tests has.
    pub(super) static TO_DOWNLOAD_FOR_TEST: std::cell::Cell<Option<Option<u32>>> = const { std::cell::Cell::new(None) };
}

/// Whether a picture made in this view can follow another's depth: on the
/// Link host it's made on, or here. (Where nothing is made at all the run
/// says so.)
pub(super) fn ready(state: &GenerateState) -> Ready {
    match (&state.remote_host, &state.remote_catalog) {
        (Some(host), Some(catalog)) if !catalog.depth => Ready::No(format!(
            "{host} doesn't have depth control. Download it there: Text to Image, Krea 2, Depth (update the app there if \
             it has no Depth)."
        )),
        (Some(_), _) => Ready::Yes,
        (None, _) if !crate::link::runs_here() => Ready::Yes,
        (None, _) if !is_installed() => Ready::No("Run Setup Requirements first: the button in the corner.".into()),
        (None, _) => to_download().map_or(Ready::Yes, Ready::Download),
    }
}

/// Download what's missing, as a job of the view's: its status has the
/// percentage and its Stop button stops it, after the file it's on.
pub(super) fn start_download(state: &mut GenerateState, ctx: &egui::Context) {
    let Some(install) = InstallGuard::acquire() else {
        state.status = "Another ComfyUI Setup or import is already running".into();
        state.status_err = true;
        return;
    };
    let (tx, rx) = mpsc::channel();
    state.rx = Some(rx);
    state.running = true;
    state.status = "Downloading depth control…".into();
    state.status_err = false;
    state.cancel.store(false, Ordering::SeqCst);
    state.stop_between_steps = true;
    let cancel = state.cancel.clone();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let _install = install;
        let ok = download_all(&tx, &ctx, &cancel);
        let _ = tx.send(RunnerMsg::Done(ok));
        ctx.request_repaint();
    });
}

fn download_all(tx: &mpsc::Sender<RunnerMsg>, ctx: &egui::Context, cancel: &AtomicBool) -> bool {
    let send = |s: String| {
        let _ = tx.send(RunnerMsg::Line(s));
        ctx.request_repaint();
    };
    let status = |s: &str| {
        let _ = tx.send(RunnerMsg::Status(s.to_string()));
        ctx.request_repaint();
    };
    let stopped = || {
        let stop = cancel.load(Ordering::SeqCst);
        if stop {
            send("== Stopped — Download goes on from here.".into());
            status("Stopped");
        }
        stop
    };

    let control = control_file();
    if !control.is_file() {
        send(format!("== Downloading depth control for Krea 2 ({CONTROL_MB} MB)…"));
        if let Some(folder) = control.parent() {
            let _ = std::fs::create_dir_all(folder);
        }
        let mut shown = None;
        let got = crate::net::download(CONTROL_URL, &control, "", &mut |note| match note {
            crate::net::Note::Progress { got, total } => {
                let pct = (got * 100).checked_div(total);
                if pct.is_some() && pct != shown && !cancel.load(Ordering::SeqCst) {
                    shown = pct;
                    status(&format!("Downloading depth control… {}%", pct.unwrap_or_default()));
                }
            }
            crate::net::Note::Retry { attempt, of, err } => {
                send(format!("   connection dropped ({err}) — retry {}/{}", attempt - 1, of - 1));
            }
        });
        if let Err(e) = got {
            send(format!("ERROR: depth control for Krea 2 failed: {e}"));
            status("Depth control didn't download — see the log");
            return false;
        }
    }
    if stopped() {
        return true;
    }
    if crate::tagger::resolve(DEPTH_FOLDER, "model.onnx").is_none() {
        send(format!("== Downloading the depth model, Depth Anything V2 Base ({MODEL_MB} MB)…"));
        let Some(download) = crate::ai_models::start_model_download(DEPTH_FOLDER) else { return false };
        while !download.done() {
            if stopped() {
                return true;
            }
            status(&format!("Downloading the depth model… {}%", download.pct()));
            std::thread::sleep(std::time::Duration::from_millis(300));
        }
        if !download.ok() {
            send(format!("ERROR: the depth model failed: {}", download.error().unwrap_or_else(|| "no reason given".into())));
            status("The depth model didn't download — see the log");
            return false;
        }
    }
    send("== Depth control is ready.".into());
    status("Depth control is ready");
    true
}

/// Why a run on this PC can't follow `depth`, if it can't.
pub(super) fn missing(depth: &Depth) -> Option<String> {
    let model = depth.is_map || crate::tagger::resolve(DEPTH_FOLDER, "model.onnx").is_some();
    if control_file().is_file() && model {
        return None;
    }
    Some("depth control isn't downloaded — open Depth over the prompt box and choose Download".into())
}

/// The map `depth`'s picture comes to, as a PNG of `size`: the middle of the
/// picture, in the new one's shape.
pub(super) fn map(depth: &Depth, size: (u32, u32)) -> Result<Vec<u8>, String> {
    if depth.is_map {
        return std::fs::read(&depth.picture).map_err(|e| e.to_string());
    }
    let picture = crate::image_cache::open_oriented(&depth.picture).map_err(|e| e.to_string())?.to_rgba8();
    let model = crate::tagger::resolve(DEPTH_FOLDER, "model.onnx").ok_or("the depth model isn't downloaded")?;
    draw(&picture, size, |seen| DepthEstimator::load(&model)?.estimate(seen))
}

fn draw(
    picture: &RgbaImage,
    (width, height): (u32, u32),
    estimate: impl FnOnce(&RgbImage) -> Result<DepthMap, String>,
) -> Result<Vec<u8>, String> {
    use image::imageops;
    let (x, y, w, h) = middle(picture.dimensions(), (width, height));
    let seen = imageops::crop_imm(picture, x, y, w, h).to_image();
    let depth = estimate(&on_white(&seen))?;
    // Where the picture is see-through there's nothing: as far as it gets.
    let solid = seen.pixels().any(|p| p[3] < 255).then(|| {
        let alpha = GrayImage::from_fn(w, h, |x, y| image::Luma([seen.get_pixel(x, y)[3]]));
        imageops::resize(&alpha, width, height, imageops::FilterType::Triangle)
    });
    let map = GrayImage::from_fn(width, height, |x, y| {
        let near = depth.sample((x as f32 + 0.5) / width as f32, (y as f32 + 0.5) / height as f32);
        let solid = solid.as_ref().map_or(1.0, |solid| f32::from(solid.get_pixel(x, y)[0]) / 255.0);
        image::Luma([(near * solid * 255.0).round() as u8])
    });
    let mut png = std::io::Cursor::new(Vec::new());
    map.write_to(&mut png, image::ImageFormat::Png).map_err(|e| e.to_string())?;
    Ok(png.into_inner())
}

/// The largest part in the middle of a picture of size `of` that has the
/// shape of `shape`: (left, top, width, height).
fn middle(of: (u32, u32), shape: (u32, u32)) -> (u32, u32, u32, u32) {
    let (w, h) = (u64::from(of.0), u64::from(of.1));
    let (sw, sh) = (u64::from(shape.0.max(1)), u64::from(shape.1.max(1)));
    let (cw, ch) = if w * sh > h * sw { ((h * sw / sh).max(1), h) } else { (w, (w * sh / sw).max(1)) };
    (((w - cw) / 2) as u32, ((h - ch) / 2) as u32, cw as u32, ch as u32)
}

fn on_white(picture: &RgbaImage) -> RgbImage {
    RgbImage::from_fn(picture.width(), picture.height(), |x, y| {
        let p = picture.get_pixel(x, y);
        let over = |c: u8| ((u32::from(c) * u32::from(p[3]) + 255 * (255 - u32::from(p[3])) + 127) / 255) as u8;
        image::Rgb([over(p[0]), over(p[1]), over(p[2])])
    })
}

/// What a map is called in ComfyUI's input folder: the same for the same
/// map, so a picture made with it finds it again.
pub(super) fn map_name(png: &[u8]) -> String {
    use std::hash::{DefaultHasher, Hasher};
    let mut hash = DefaultHasher::new();
    hash.write(png);
    format!("clarity_depth_{:016x}.png", hash.finish())
}

/// Put the app's node in ComfyUI, or this version's in an older one's place.
/// True when ComfyUI has to start again to have it.
pub(super) fn install_node(comfy: &Path) -> Result<bool, String> {
    let folder = comfy.join("custom_nodes");
    let file = folder.join(NODE_FILE);
    if std::fs::read(&file).is_ok_and(|there| there == NODE_CODE.as_bytes()) {
        return Ok(false);
    }
    std::fs::create_dir_all(&folder)
        .and_then(|()| std::fs::write(&file, NODE_CODE))
        .map_err(|e| format!("couldn't put the depth node in ComfyUI ({}): {e}", file.display()))?;
    Ok(true)
}

/// The ComfyUI that's running has the node.
pub(super) fn server_has_node(agent: &ureq::Agent) -> bool {
    agent
        .get(&format!("{SERVER_URL}/object_info/{NODE}"))
        .call()
        .map_err(|e| e.to_string())
        .and_then(read_json)
        .is_ok_and(|nodes| nodes.get(NODE).is_some())
}

/// Have the model of `graph` follow the map ComfyUI has as `map`: the link
/// to the model that does.
pub(super) fn add_to(
    graph: &mut serde_json::Map<String, serde_json::Value>,
    model: &serde_json::Value,
    vae: &serde_json::Value,
    strength: f32,
    map: &str,
) -> serde_json::Value {
    use serde_json::json;
    graph.insert("20".into(), json!({"class_type": "LoadImage", "inputs": {"image": map}}));
    graph.insert(
        "21".into(),
        json!({"class_type": NODE, "inputs": {
            "model": model, "vae": vae, "image": ["20", 0], "control_name": CONTROL, "strength": strength
        }}),
    );
    json!(["21", 0])
}

/// What a picture of the app's own followed, from its graph's `nodes`: the
/// map it was made with.
pub(super) fn of_graph(nodes: &serde_json::Map<String, serde_json::Value>) -> Option<Depth> {
    let node = &nodes.values().find(|n| n["class_type"] == NODE)?["inputs"];
    let map = nodes.get(node["image"].get(0)?.as_str()?)?["inputs"]["image"].as_str()?;
    let strength = node["strength"].as_f64()? as f32;
    plain_model_name(map).then(|| Depth { picture: sent_map(map), strength, is_map: true })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    /// The part of the picture that's read has the new picture's shape, as
    /// large as it gets, from the middle.
    #[test]
    fn the_middle_of_the_picture_is_read() {
        assert_eq!(middle((1000, 1000), (1024, 1024)), (0, 0, 1000, 1000));
        assert_eq!(middle((1600, 900), (1024, 1024)), (350, 0, 900, 900));
        assert_eq!(middle((900, 1600), (1024, 1024)), (0, 350, 900, 900));
        assert_eq!(middle((1000, 1000), (1216, 832)), (0, 158, 1000, 684));
        assert_eq!(middle((3, 4000), (1216, 832)), (0, 1999, 3, 2));
        assert_eq!(middle((1, 1), (1216, 832)), (0, 0, 1, 1));
    }

    /// The map is as large as the new picture, near is white, and where the
    /// picture is see-through it's as far as it gets.
    #[test]
    fn the_map_is_drawn_from_the_depth() {
        // Solid on the left, nothing on the right.
        let picture = RgbaImage::from_fn(200, 100, |x, _| if x < 100 { Rgba([10, 20, 30, 255]) } else { Rgba([10, 20, 30, 0]) });
        let png = draw(&picture, (128, 64), |seen| {
            assert_eq!(seen.dimensions(), (200, 100));
            assert_eq!((seen.get_pixel(0, 0).0, seen.get_pixel(199, 0).0), ([10, 20, 30], [255, 255, 255]), "on white");
            // Nearer the lower it is.
            Ok(DepthMap { w: 1, h: 2, data: vec![0.5, 1.0] })
        })
        .unwrap();
        let map = image::load_from_memory(&png).unwrap();
        assert_eq!(map.color(), image::ColorType::L8);
        let map = map.to_luma8();
        assert_eq!(map.dimensions(), (128, 64));
        let at = |x, y| map.get_pixel(x, y)[0];
        assert!((126..=130).contains(&at(5, 0)) && at(5, 63) > 250, "{} {}", at(5, 0), at(5, 63));
        assert_eq!((at(120, 0), at(120, 63)), (0, 0));
    }

    /// A map has one name, and another map another; the name is one that
    /// stays inside ComfyUI's folder.
    #[test]
    fn a_map_is_named_by_what_is_in_it() {
        let name = map_name(b"a map");
        assert_eq!(name, map_name(b"a map"));
        assert_ne!(name, map_name(b"another map"));
        assert!(plain_model_name(&name) && name.ends_with(".png"));
    }

    /// The node is written once, and again when it isn't this version's.
    #[test]
    fn the_node_is_kept_up_to_date() {
        let comfy = std::env::temp_dir().join(format!("clarity_depth_node_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&comfy);
        assert_eq!(install_node(&comfy), Ok(true));
        assert_eq!(install_node(&comfy), Ok(false));
        let file = comfy.join("custom_nodes").join(NODE_FILE);
        std::fs::write(&file, "an older one").unwrap();
        assert_eq!(install_node(&comfy), Ok(true));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), NODE_CODE);
        std::fs::remove_dir_all(&comfy).unwrap();
        // It registers the node the app's workflows name, with the inputs
        // they give it.
        assert!(NODE_CODE.contains(&format!("NODE_CLASS_MAPPINGS = {{\"{NODE}\": {NODE}}}")));
        for input in ["model", "vae", "image", "control_name", "strength"] {
            assert!(NODE_CODE.contains(&format!("\"{input}\": (")), "{input}");
        }
    }

    /// The real model on a real picture: a ball in front of a wall. Skips
    /// where the model isn't downloaded.
    #[test]
    fn a_ball_is_nearer_than_the_wall() {
        if crate::tagger::resolve(DEPTH_FOLDER, "model.onnx").is_none() {
            return;
        }
        let (w, h) = (640, 480);
        let ball = RgbaImage::from_fn(w, h, |x, y| {
            let (dx, dy) = ((x as f32 - 320.0) / 130.0, (y as f32 - 260.0) / 130.0);
            let r = dx * dx + dy * dy;
            if r < 1.0 {
                let light = (0.25 + 0.75 * ((1.0 - r).sqrt() * 0.7 - dx * 0.3 - dy * 0.5).clamp(0.0, 1.0)) * 255.0;
                Rgba([light as u8, (light * 0.35) as u8, (light * 0.25) as u8, 255])
            } else if y > 380 {
                let shade = 120 + (y - 380) as u8 / 2;
                Rgba([shade, shade, shade, 255])
            } else {
                Rgba([150, 155, 160, 255])
            }
        });
        let path = std::env::temp_dir().join(format!("clarity_depth_ball_{}.png", std::process::id()));
        ball.save(&path).unwrap();
        let png = map(&Depth { picture: path.clone(), strength: 1.0, is_map: false }, (832, 1216)).unwrap();
        std::fs::remove_file(&path).unwrap();
        let map = image::load_from_memory(&png).unwrap().to_luma8();
        assert_eq!(map.dimensions(), (832, 1216));
        let at = |x: u32, y: u32| map.get_pixel(x, y)[0];
        assert!(at(416, 640) > at(30, 200) + 60 && at(416, 640) > at(800, 200) + 60, "{} {} {}", at(416, 640), at(30, 200), at(800, 200));
    }
}
