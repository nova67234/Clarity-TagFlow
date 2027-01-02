//! Pixal3D's view, drawn headless in the column the right panel gives it and
//! driven with clicks and typing.

use super::super::{INSTALLED_FOR_TEST, RUNS_FOR_TEST, RunSettings, installed_in, run_args, site_packages};
use super::*;
use crate::slider::rig::Rig;

const LEFT: f32 = 20.0;
const TOP: f32 = 4.0;
const WIDTH: f32 = 376.0;

struct View {
    /// The view's own faces are installed (they're there from the frame
    /// after, as at the app's start).
    fonts: bool,
    state: Pixal3DState,
    /// The file selected in the browser.
    current: Option<PathBuf>,
    height: f32,
    /// What the view took of its column, last frame.
    used: egui::Rect,
}

fn scene(ui: &mut egui::Ui, v: &mut View) {
    if !v.fonts {
        let mut fonts = egui::FontDefinitions::default();
        crate::tag_manager::add_fonts(&mut fonts);
        ui.ctx().set_fonts(fonts);
        v.fonts = true;
        return;
    }
    let column = egui::Rect::from_min_size(egui::pos2(LEFT, TOP), egui::vec2(WIDTH, v.height));
    v.used = ui
        .scope_builder(egui::UiBuilder::new().max_rect(column), |ui| {
            show(ui, &mut v.state, v.current.as_deref());
            ui.min_rect()
        })
        .inner;
}

/// The view in a column `height` tall with `current` selected, settled, on a
/// PC the setup got as far as `installed` says.
fn view(height: f32, installed: Installed, current: Option<&Path>) -> Rig<View> {
    INSTALLED_FOR_TEST.set(Some(installed));
    RUNS_FOR_TEST.with_borrow_mut(Vec::clear);
    let state = Pixal3DState { hf_token: String::new(), last_glb: None, ..Default::default() };
    let current = current.map(Path::to_path_buf);
    let mut rig = Rig::new(View { fonts: false, state, current, height, used: egui::Rect::NOTHING }, scene);
    rig.screen = egui::vec2(640.0, height + 2.0 * TOP);
    rig.idle();
    rig
}

/// Where `text` is painted (once).
fn text(rig: &Rig<View>, text: &str) -> egui::Rect {
    let found = rig.texts(text);
    assert_eq!(found.len(), 1, "{text:?} is painted {} times", found.len());
    found[0]
}

fn shown(rig: &Rig<View>, text: &str) -> bool {
    !rig.texts(text).is_empty()
}

fn click_text(rig: &mut Rig<View>, what: &str) {
    let at = text(rig, what).center();
    rig.click(at);
    rig.idle();
}

fn assert_fills(rig: &Rig<View>, what: &str) {
    let (used, height) = (rig.state.used, rig.state.height);
    assert!(
        (used.top() - TOP).abs() < 0.01 && (used.height() - height).abs() < 0.01 && (used.width() - WIDTH).abs() < 0.01,
        "{what}: the view took {used:?} of a {WIDTH} × {height} column"
    );
}

/// A picture on disk, `w` × `h`.
fn picture(test: &str, w: u32, h: u32) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ctf_pixal3d_{test}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("a cat.png");
    image::RgbaImage::from_pixel(w, h, image::Rgba([200, 90, 40, 255])).save(&path).unwrap();
    path
}

/// The picture takes what the rows under it leave, whatever is open there:
/// the view fills its card and runs past it nowhere.
#[test]
fn the_view_fills_its_card_and_no_more() {
    let mut rig = view(640.0, Installed::Yes, None);
    assert_fills(&rig, "as it opens");
    for setting in SETTINGS {
        rig.state.state.open_setting = Some(setting);
        rig.idle();
        assert_fills(&rig, &format!("with {setting:?} open"));
    }
    rig.state.state.show_log = true;
    rig.state.state.open_setting = None;
    rig.idle();
    assert_fills(&rig, "with the log open");

    // Too short for all of it, it scrolls inside the card.
    let mut rig = view(320.0, Installed::Yes, None);
    rig.state.state.open_setting = Some(Setting::Quality);
    rig.idle();
    assert!(rig.state.used.bottom() <= TOP + 320.0 + 0.01, "the view took {:?}", rig.state.used);
}

/// Each segment opens its own setting, whose controls keep to the room
/// that's made for them: the last one ends over the segments.
#[test]
fn a_segment_opens_its_setting() {
    let mut rig = view(640.0, Installed::Yes, None);
    for (name, last) in [("Resolution", "Low VRAM"), ("Quality", "Texture"), ("Mesh", "Texture"), ("Seed", "Random")] {
        let top = text(&rig, name).top();
        click_text(&mut rig, name);
        let row = rig.texts(last).into_iter().min_by(|a, b| a.top().total_cmp(&b.top())).unwrap();
        assert!(row.bottom() + EDITOR_FOOT <= top + 1.0, "{name}: {last:?} at {row:?} runs into the segments at {top}");
        // The same segment again closes it.
        let at = text_of(&rig, name).center();
        rig.click(at);
        rig.idle();
        assert_eq!(rig.state.state.open_setting, None, "{name} didn't close");
    }
}

/// The lowest place `text` is painted: a segment's name, under a control's
/// label that says the same.
fn text_of(rig: &Rig<View>, text: &str) -> egui::Rect {
    rig.texts(text).into_iter().max_by(|a, b| a.top().total_cmp(&b.top())).unwrap_or_else(|| panic!("{text:?} isn't painted"))
}

/// The segments say what is set.
#[test]
fn the_segments_say_what_is_set() {
    let mut rig = view(640.0, Installed::Yes, None);
    for value in ["1024", "Standard", "1M · 4K", "Random"] {
        text(&rig, value);
    }
    let s = &mut rig.state.state;
    s.settings.resolution = 1536;
    s.settings.texture.steps = 20;
    s.settings.triangles = 250_000;
    s.settings.texture_size = 2048;
    s.settings.seed = 77;
    s.randomize_seed = false;
    rig.idle();
    for value in ["1536", "Custom", "250k · 2K", "77"] {
        text(&rig, value);
    }
}

#[test]
fn a_value_is_chosen_with_a_click() {
    let mut rig = view(640.0, Installed::Yes, None);
    click_text(&mut rig, "Resolution");
    click_text(&mut rig, "1536");
    assert_eq!(rig.state.state.settings.resolution, 1536);
    rig.state.state.open_setting = Some(Setting::Mesh);
    rig.idle();
    text(&rig, "1000k");
    click_text(&mut rig, "1K");
    assert_eq!((rig.state.state.settings.texture_size, rig.state.state.settings.triangles), (1024, TRIANGLES));
}

/// Generate 3D is there for a picture: the run gets it and everything set.
#[test]
fn generate_runs_with_what_is_set() {
    let path = picture("run", 40, 30);
    let mut rig = view(640.0, Installed::Yes, Some(&path));
    text(&rig, "a cat.png");
    rig.state.state.randomize_seed = false;
    rig.state.state.settings = RunSettings {
        seed: 5,
        resolution: 1536,
        low_vram: false,
        structure: Stage { steps: 9, guidance: 6.5 },
        shape: Stage { steps: 10, guidance: 7.0 },
        texture: Stage { steps: 11, guidance: 2.0 },
        triangles: 200_000,
        texture_size: 2048,
    };
    rig.idle();
    click_text(&mut rig, "Generate 3D");
    let runs = RUNS_FOR_TEST.with_borrow(Clone::clone);
    assert_eq!(runs.len(), 1);
    let has = |name: &str, value: &str| runs[0].windows(2).any(|w| w[0] == name && w[1] == value);
    assert!(has("--image", &path.to_string_lossy()));
    for (name, value) in [
        ("--seed", "5"),
        ("--resolution", "1536"),
        ("--ss_steps", "9"),
        ("--shape_steps", "10"),
        ("--tex_steps", "11"),
        ("--ss_guidance", "6.5"),
        ("--shape_guidance", "7"),
        ("--tex_guidance", "2"),
        ("--triangles", "200000"),
        ("--texture_size", "2048"),
    ] {
        assert!(has(name, value), "{name} {value} isn't in {:?}", runs[0]);
    }
    assert!(!runs[0].iter().any(|a| a == "--low_vram"));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// Untouched, a run is what Pixal3D's own command line makes.
#[test]
fn the_defaults_are_pixal3ds_own() {
    let args = run_args(Path::new("a.png"), Path::new("a.glb"), Path::new("w"), &RunSettings::default());
    let args = args.join(" ");
    for part in [
        "--triangles 1000000 --texture_size 4096",
        "--ss_steps 12 --shape_steps 12 --tex_steps 12",
        "--ss_guidance 7.5 --shape_guidance 7.5 --tex_guidance 1",
        "--low_vram",
    ] {
        assert!(args.contains(part), "{part:?} isn't in {args:?}");
    }
}

/// Without a picture there's nothing to run on, and the box says so; a
/// video isn't one.
#[test]
fn a_run_needs_a_picture() {
    let mut rig = view(640.0, Installed::Yes, None);
    text(&rig, "Pick a picture in the browser");
    click_text(&mut rig, "Generate 3D");
    rig.state.current = Some("clip.mp4".into());
    rig.idle();
    text(&rig, "Videos can't be used: pick a picture");
    click_text(&mut rig, "Generate 3D");
    assert!(RUNS_FOR_TEST.with_borrow(Vec::is_empty));
    assert!(!rig.state.state.show_setup);
}

/// Until the setup is through the status says so, and Generate 3D shows
/// where it is.
#[test]
fn it_says_when_setup_is_needed() {
    let path = picture("setup", 40, 30);
    for (installed, note) in [(Installed::No, "NVIDIA GPU required"), (Installed::NoExporter, "One part missing")] {
        let mut rig = view(640.0, installed, Some(&path));
        text(&rig, "Setup needed");
        assert!(!shown(&rig, "Ready"));
        // What a setup that couldn't build nvdiffrast ends on.
        rig.state.state.status = "Requirements installed".into();
        rig.idle();
        text(&rig, "Setup needed");
        click_text(&mut rig, "Generate 3D");
        assert!(RUNS_FOR_TEST.with_borrow(Vec::is_empty));
        text(&rig, "Setup Requirements");
        text(&rig, note);
    }
    let mut rig = view(640.0, Installed::Yes, Some(&path));
    text(&rig, "Ready");
    rig.state.state.show_setup = true;
    rig.idle();
    text(&rig, "Installed");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// On a Link host the view is as ready as that PC is; and a computer that
/// can't run it, with no host, says how to get one.
#[test]
fn it_runs_on_a_link_host() {
    use super::super::remote::PLACE_FOR_TEST;
    let path = picture("host", 40, 30);
    let mut rig = view(640.0, Installed::No, Some(&path));
    let host = |ready| Some(Place::Host { name: "STUDIO".into(), ready });

    PLACE_FOR_TEST.set(host(true));
    rig.idle();
    text(&rig, "Ready");
    click_text(&mut rig, "Generate 3D");
    assert_eq!(RUNS_FOR_TEST.with_borrow(Vec::len), 1);
    rig.state.state.show_setup = true;
    rig.idle();
    text(&rig, "Runs on STUDIO");
    assert!(!shown(&rig, "Setup Requirements"));

    PLACE_FOR_TEST.set(host(false));
    rig.state.state.show_setup = false;
    rig.idle();
    text(&rig, "Setup needed");
    click_text(&mut rig, "Generate 3D");
    assert_eq!(RUNS_FOR_TEST.with_borrow(Vec::len), 1, "nothing runs there yet");
    text(&rig, "Runs on STUDIO");

    PLACE_FOR_TEST.set(Some(Place::Nowhere("Connect to a PC.".into())));
    rig.state.state.show_setup = false;
    rig.idle();
    text(&rig, NO_PC);
    click_text(&mut rig, "Generate 3D");
    text(&rig, "Connect to a PC.");
    click_text(&mut rig, "Open Link settings");
    assert!(crate::settings::tab_asked_for(&rig.ctx) == Some(crate::settings::SettingsTab::Link));
    assert!(!rig.state.state.show_setup);
    PLACE_FOR_TEST.set(None);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// The setup is through once each of its parts is there, whatever else is:
/// one that stopped half way isn't "Ready".
#[test]
fn half_a_setup_is_not_one() {
    let base = std::env::temp_dir().join(format!("ctf_pixal3d_parts_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let site = site_packages(&base);
    let src = base.join("Pixal3D-master");
    let file = |path: PathBuf| {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, "").unwrap();
    };
    file(super::super::python_in(&base));
    file(src.join("inference.py"));
    file(src.join("weights").join("pipeline.json"));
    for part in ["torch", "cumesh"] {
        std::fs::create_dir_all(site.join(part)).unwrap();
    }
    file(site.join("o_voxel_vb_ap").join("postprocess.py"));
    assert_eq!(installed_in(&base), Installed::No);
    for part in ["moge", "trimesh"] {
        std::fs::create_dir_all(site.join(part)).unwrap();
    }
    assert_eq!(installed_in(&base), Installed::NoExporter);
    std::fs::create_dir_all(site.join("nvdiffrast")).unwrap();
    assert_eq!(installed_in(&base), Installed::Yes);
    let _ = std::fs::remove_dir_all(&base);
}

/// Whatever Pixal3D's programs keep is under its own folder, the temporary
/// files as well; and what the setup clears away is only what it's done with.
#[test]
fn it_keeps_to_its_own_folder() {
    use super::super::{clear_leftovers, own_folders};
    let base = std::env::temp_dir().join(format!("ctf_pixal3d_own_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let folders = own_folders(&base);
    let of = |name: &str| folders.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("{name} isn't set")).1.clone();
    for name in [
        "HF_HOME", "HF_HUB_CACHE", "HF_MODULES_CACHE", "HF_XET_CACHE", "TORCH_HOME", "PIP_CACHE_DIR", "MPLCONFIGDIR",
        "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "XDG_CACHE_HOME", "TMP", "TEMP", "TMPDIR",
    ] {
        let folder = of(name);
        assert!(folder.starts_with(&base) && folder != base, "{name} is {folder:?}");
        std::fs::create_dir_all(folder).unwrap();
    }
    assert_eq!(of("PYTHONNOUSERSITE"), Path::new("1"));
    for name in ["PYTHONPATH", "PYTHONHOME"] {
        assert_eq!(of(name), Path::new(""));
    }
    let model = of("HF_HUB_CACHE").join("model.safetensors");
    std::fs::write(&model, "").unwrap();
    clear_leftovers(&base);
    assert!(model.exists() && of("TORCH_HOME").exists());
    assert!(!of("PIP_CACHE_DIR").exists() && !of("TMP").exists());
    let _ = std::fs::remove_dir_all(&base);
}

/// MoGe's newest version doesn't fit the rest of Pixal3D's list, so the setup
/// asks for the one that does — once, and leaves the other lines alone.
#[test]
fn the_setup_pins_moge() {
    use super::super::pin_moge;
    let list = "git+https://github.com/microsoft/MoGe.git\r\npillow==12.0.0\r\ntrimesh==4.10.1";
    let pinned = pin_moge(list).unwrap();
    let lines: Vec<&str> = pinned.lines().collect();
    assert_eq!(lines[1..], ["pillow==12.0.0", "trimesh==4.10.1"]);
    let commit = lines[0].strip_prefix("git+https://github.com/microsoft/MoGe.git@").unwrap();
    assert!(commit.len() == 40 && commit.chars().all(|c| c.is_ascii_hexdigit()), "{commit}");
    assert_eq!(pin_moge(&pinned), None);
    assert_eq!(pin_moge("trimesh==4.10.1"), None);
}

/// The picture chosen comes in by itself, and another one replaces it; one
/// that can't be read says so.
#[test]
fn the_picture_is_shown() {
    let wait = |rig: &mut Rig<View>, done: fn(&Preview) -> bool| {
        let start = Instant::now();
        while !done(&rig.state.state.preview) {
            assert!(start.elapsed() < Duration::from_secs(10), "the picture never came");
            std::thread::sleep(Duration::from_millis(5));
            rig.idle();
        }
    };
    let path = picture("shown", 300, 200);
    let mut rig = view(640.0, Installed::Yes, Some(&path));
    wait(&mut rig, |p| p.tex.is_some());
    assert!((rig.state.state.preview.tex.as_ref().unwrap().aspect_ratio() - 1.5).abs() < 0.01);

    let broken = path.with_file_name("broken.png");
    std::fs::write(&broken, "not a picture").unwrap();
    rig.state.current = Some(broken);
    rig.idle();
    wait(&mut rig, |p| p.failed);
    rig.idle();
    text(&rig, "This picture can't be shown");
    assert!(rig.state.state.preview.tex.is_none());
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// A long file name stops short of Generate 3D.
#[test]
fn a_long_name_keeps_to_its_room() {
    let long = "a very long picture name that goes on and on, well past the button at the end of its row.png";
    let rig = view(640.0, Installed::Yes, Some(Path::new(long)));
    let (name, button) = (text(&rig, long), text(&rig, "Generate 3D"));
    assert!(name.right() < button.left() - 18.0, "{name:?} runs into {button:?}");
    assert_fills(&rig, "with a long name");
}
