//! Pixal3D — image→3D generation panel. It needs an NVIDIA CUDA GPU: a computer
//! without one (every Mac) runs it on a PC connected through Link ([`remote`]).
//!
//! The view ([`view`]) has the generators' layout: the picture, the settings of
//! TencentARC's Pixal3D web app (seed, resolution, the three stages' steps and
//! guidance, the mesh's triangles and texture size) and the log.
//!
//! Backend status: fully wired. "Setup Requirements" provisions a self-contained
//! runtime (standalone Python + cu128 PyTorch + prebuilt CUDA-kernel wheels +
//! the vendored o_voxel GLB exporter) and downloads all model weights from public
//! sources — no Hugging Face login needed (DINOv3 comes from the open camenduru
//! mirror; the gated RMBG-2.0 is swapped for ZhengPeng7/BiRefNet). Everything it
//! puts on the PC is in its own folder, `tools/pixal3d` ([`own_folders`]).
//! Generate runs real inference and writes a PNG-textured GLB, shown in the centre
//! viewer (src/scene3d.rs), through a runner of our own ([`RUNNER_PY`]): Pixal3D's
//! command line has no flags for most of the settings. Requires an NVIDIA GPU;
//! nothing is compiled, so no CUDA Toolkit or MSVC.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::time::SystemTime;

use eframe::egui;
use serde::{Deserialize, Serialize};

mod remote;
mod view;
pub(crate) use remote::remote_run;
#[cfg(test)]
pub(crate) use remote::{run_for_test, seed_for_test};
pub use view::show;

/// Messages streamed from a background runner (setup / generate) to the UI.
enum RunnerMsg {
    Line(String),
    /// Update the header status text.
    Status(String),
    /// A generation finished and wrote this GLB — show it in the centre viewer.
    Output(PathBuf),
    Done(bool),
}

/// One of the pipeline's three stages: how many steps it takes, and how
/// closely it follows the picture.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
struct Stage {
    steps: i32,
    guidance: f32,
}

/// What a run is made with, each at Pixal3D's own default.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(default)]
struct RunSettings {
    seed: i64,
    /// 1024 or 1536: the two its pipeline has.
    resolution: i32,
    /// Load the models one at a time (~10-12 GB of VRAM, not ~18).
    low_vram: bool,
    /// The rough form, then the surface, then its colours and materials.
    structure: Stage,
    shape: Stage,
    texture: Stage,
    /// The most triangles the GLB keeps, and the size of its texture.
    triangles: i32,
    texture_size: i32,
}

const STRUCTURE: Stage = Stage { steps: 12, guidance: 7.5 };
const SHAPE: Stage = Stage { steps: 12, guidance: 7.5 };
const TEXTURE: Stage = Stage { steps: 12, guidance: 1.0 };
const TRIANGLES: i32 = 1_000_000;
const TEXTURE_SIZE: i32 = 4096;
/// What the view offers of these two.
const RESOLUTIONS: [i32; 2] = [1024, 1536];
const TEXTURE_SIZES: [i32; 3] = [1024, 2048, 4096];

impl Default for RunSettings {
    fn default() -> Self {
        Self {
            seed: 0,
            resolution: 1024,
            low_vram: true,
            structure: STRUCTURE,
            shape: SHAPE,
            texture: TEXTURE,
            triangles: TRIANGLES,
            texture_size: TEXTURE_SIZE,
        }
    }
}

impl RunSettings {
    /// These, if they're ones the view can set: another PC's aren't taken as
    /// given.
    fn in_range(self) -> Result<RunSettings, String> {
        let stage = |s: &Stage| (1..=50).contains(&s.steps) && (0.0..=12.0).contains(&s.guidance);
        let ok = RESOLUTIONS.contains(&self.resolution)
            && [&self.structure, &self.shape, &self.texture].into_iter().all(stage)
            && (10_000..=TRIANGLES).contains(&self.triangles)
            && TEXTURE_SIZES.contains(&self.texture_size);
        if ok { Ok(self) } else { Err("That job's settings aren't allowed".into()) }
    }
}

pub struct Pixal3DState {
    settings: RunSettings,
    randomize_seed: bool,
    /// The setting open over the settings bar, if one is.
    open_setting: Option<view::Setting>,
    /// The chosen picture, as the view shows it.
    preview: view::Preview,
    /// Hugging Face token, for a gated model of one's own (kept encrypted).
    hf_token: String,
    /// The setup button's card is open.
    show_setup: bool,
    show_log: bool,
    /// When the log was last copied, and whether it could be.
    copy_flash: Option<(std::time::Instant, bool)>,
    // --- Status / background runner ---
    status: String,
    status_err: bool,
    log: Vec<String>,
    rx: Option<Receiver<RunnerMsg>>,
    running: bool,
    orb: crate::ai_orb::AiOrb,
    /// The most recently generated GLB, shown in the centre 3D viewer. Seeded on
    /// startup with the newest model already in the outputs dir (if any).
    pub last_glb: Option<PathBuf>,
}

impl Default for Pixal3DState {
    fn default() -> Self {
        Self {
            settings: RunSettings::default(),
            randomize_seed: true,
            open_setting: None,
            preview: view::Preview::default(),
            hf_token: load_hf_token(),
            show_setup: false,
            show_log: false,
            copy_flash: None,
            status: "Ready".to_string(),
            status_err: false,
            log: Vec::new(),
            rx: None,
            running: false,
            orb: crate::ai_orb::AiOrb::default(),
            last_glb: latest_glb(),
        }
    }
}

/// Newest `.glb` in the Pixal3D outputs dir, so a previously generated model is
/// shown in the centre viewer when the app restarts.
fn latest_glb() -> Option<PathBuf> {
    let dir = base_dir().join("outputs");
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("glb")))
        .max_by_key(|p| p.metadata().and_then(|m| m.modified()).ok())
}

/// Take in what the background job (the setup or a run) has said since.
fn drain_runner(state: &mut Pixal3DState, ctx: &egui::Context) {
    if let Some(rx) = &state.rx {
        let mut finished = false;
        while let Ok(msg) = rx.try_recv() {
            match msg {
                RunnerMsg::Line(line) => state.log.push(line),
                RunnerMsg::Status(s) => state.status = s,
                RunnerMsg::Output(path) => state.last_glb = Some(path),
                RunnerMsg::Done(ok) => {
                    state.running = false;
                    finished = true;
                    state.status_err = !ok;
                }
            }
        }
        if finished {
            state.rx = None;
        }
        if state.running {
            ctx.request_repaint();
        }
    }
}

/// The install folder, and the Python in it.
fn base_dir() -> PathBuf {
    crate::tagger::models_root().join("pixal3d")
}

fn python_in(base: &Path) -> PathBuf {
    if cfg!(windows) {
        base.join("python").join("python.exe")
    } else {
        base.join("python").join("bin").join("python3")
    }
}

/// Where that Python's packages are.
fn site_packages(base: &Path) -> PathBuf {
    if cfg!(windows) {
        base.join("python").join("Lib").join("site-packages")
    } else {
        base.join("python").join("lib").join("python3.12").join("site-packages")
    }
}

/// Where Pixal3D's programs keep what they download or put aside, all of it
/// under `base`: left alone they'd use folders all over the user's own
/// (`.cache`, `.triton`, pip's, the temp folder). The packages of a Python the
/// user has are kept out of it the same way.
fn own_folders(base: &Path) -> Vec<(&'static str, PathBuf)> {
    let cache = base.join("cache");
    let hf = cache.join("huggingface");
    let tmp = base.join("tmp");
    vec![
        ("HF_HUB_CACHE", hf.join("hub")),
        ("HF_MODULES_CACHE", hf.join("modules")),
        ("HF_XET_CACHE", hf.join("xet")),
        ("HF_HOME", hf),
        ("TORCH_HOME", cache.join("torch")),
        ("PIP_CACHE_DIR", cache.join("pip")),
        ("MPLCONFIGDIR", cache.join("matplotlib")),
        ("CUDA_CACHE_PATH", cache.join("cuda")),
        ("TRITON_CACHE_DIR", cache.join("triton")),
        ("XDG_CACHE_HOME", cache),
        ("TMP", tmp.clone()),
        ("TEMP", tmp.clone()),
        ("TMPDIR", tmp),
        ("PYTHONNOUSERSITE", "1".into()),
        // (Set to nothing is the same to Python as not set.)
        ("PYTHONPATH", PathBuf::new()),
        ("PYTHONHOME", PathBuf::new()),
    ]
}

/// Remove what the setup only needed while it ran: pip's copies of what is
/// installed by now, and temporary files.
fn clear_leftovers(base: &Path) {
    let _ = std::fs::remove_dir_all(base.join("cache").join("pip"));
    let _ = std::fs::remove_dir_all(base.join("tmp"));
}

/// How far the setup got.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Installed {
    /// Not run yet, or it stopped before it was through.
    No,
    /// All but nvdiffrast (older versions of the app had to compile it, which
    /// mostly failed): a run would do all its work and then have nothing to
    /// save the model with.
    NoExporter,
    Yes,
}

/// What is there of what a run needs. (The setup carries on past a step that
/// failed, so having the source and the Python says little: each step's own
/// package is looked for.)
fn installed() -> Installed {
    #[cfg(test)]
    if let Some(installed) = INSTALLED_FOR_TEST.get() {
        return installed;
    }
    if crate::link::runs_here() { installed_in(&base_dir()) } else { Installed::No }
}

/// It's all there: a run can start on this PC.
pub(crate) fn is_ready() -> bool {
    installed() == Installed::Yes
}

fn installed_in(base: &Path) -> Installed {
    let src = base.join("Pixal3D-master");
    let site = site_packages(base);
    let core = [
        python_in(base),
        src.join("inference.py"),
        src.join("weights").join("pipeline.json"),
        site.join("torch"),
        // (Pixal3D's own requirements go in all together or not at all.)
        site.join("moge"),
        site.join("trimesh"),
        site.join("cumesh"),
        site.join("o_voxel_vb_ap").join("postprocess.py"),
    ];
    if !core.iter().all(|part| part.exists()) {
        Installed::No
    } else if !site.join("nvdiffrast").exists() {
        Installed::NoExporter
    } else {
        Installed::Yes
    }
}

#[cfg(test)]
thread_local! {
    /// What [`installed`] answers in a test, whatever this machine has.
    static INSTALLED_FOR_TEST: std::cell::Cell<Option<Installed>> = const { std::cell::Cell::new(None) };
    /// The runs a test's clicks would have started, as their arguments.
    static RUNS_FOR_TEST: std::cell::RefCell<Vec<Vec<String>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Pixal3D's own `inference.py`, run with everything the view sets. Its
/// command line takes only the seed, the resolution and Low VRAM, but the
/// function under it takes each stage's steps and guidance; the mesh's size
/// is written into its call to the GLB exporter, so it's changed there.
const RUNNER_PY: &str = r#"# Written by Clarity TagFlow before each run: changes here are lost.
import argparse, os, sys
sys.path.insert(0, os.getcwd())

p = argparse.ArgumentParser()
for name in ("image", "output", "model_path"):
    p.add_argument("--" + name, required=True)
for name in ("seed", "resolution", "triangles", "texture_size", "ss_steps", "shape_steps", "tex_steps"):
    p.add_argument("--" + name, type=int, required=True)
for name in ("ss_guidance", "shape_guidance", "tex_guidance"):
    p.add_argument("--" + name, type=float, required=True)
p.add_argument("--low_vram", action="store_true")
a = p.parse_args()

import inference

exporter = getattr(inference.o_voxel, "postprocess", None)
if exporter is None:
    sys.exit("ERROR: the GLB exporter is missing (nvdiffrast): run Setup Requirements again.")
to_glb = exporter.to_glb


def sized(*args, **kwargs):
    kwargs.update(decimation_target=a.triangles, texture_size=a.texture_size)
    return to_glb(*args, **kwargs)


exporter.to_glb = sized

# The depth model moved there; where Pixal3D looks for it there's nothing left.
load_moge = inference.load_moge_model
inference.load_moge_model = lambda device="cuda", *_, **__: load_moge(device, "microsoft/moge-2-vitl")

inference.run_inference(
    image_path=a.image, output_path=a.output, seed=a.seed, model_path=a.model_path,
    low_vram=a.low_vram, resolution=a.resolution,
    ss_sampling_steps=a.ss_steps, ss_guidance_strength=a.ss_guidance,
    shape_slat_sampling_steps=a.shape_steps, shape_slat_guidance_strength=a.shape_guidance,
    tex_slat_sampling_steps=a.tex_steps, tex_slat_guidance_strength=a.tex_guidance,
)
"#;

/// [`RUNNER_PY`]'s arguments for a run.
fn run_args(image: &Path, out: &Path, weights: &Path, s: &RunSettings) -> Vec<String> {
    let mut args: Vec<String> = [
        ("--image", image.to_string_lossy().into_owned()),
        ("--output", out.to_string_lossy().into_owned()),
        ("--model_path", weights.to_string_lossy().into_owned()),
        ("--seed", s.seed.to_string()),
        ("--resolution", s.resolution.to_string()),
        ("--triangles", s.triangles.to_string()),
        ("--texture_size", s.texture_size.to_string()),
        ("--ss_steps", s.structure.steps.to_string()),
        ("--shape_steps", s.shape.steps.to_string()),
        ("--tex_steps", s.texture.steps.to_string()),
        ("--ss_guidance", s.structure.guidance.to_string()),
        ("--shape_guidance", s.shape.guidance.to_string()),
        ("--tex_guidance", s.texture.guidance.to_string()),
    ]
    .into_iter()
    .flat_map(|(name, value)| [name.to_string(), value])
    .collect();
    if s.low_vram {
        args.push("--low_vram".to_string());
    }
    args
}

/// Make a 3D model of `img`, on this PC or on a Link host ([`remote::place`]):
/// a GLB in `tools/pixal3d/outputs`, with its log to the view's.
fn start_generate(state: &mut Pixal3DState, ctx: &egui::Context, img: &Path) {
    if state.randomize_seed {
        // Derive a fresh seed; no rng crate, so fold the wall clock.
        let n = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_nanos() as i64).unwrap_or(0);
        state.settings.seed = (n.unsigned_abs() % 1_000_000) as i64;
    }
    let host = match remote::place() {
        remote::Place::Host { .. } => crate::link::remote_3d(),
        _ => None,
    };
    let token = state.hf_token.trim().to_string();
    let settings = state.settings.clone();
    let img = img.to_path_buf();
    let stem = img.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
    let out = base_dir().join("outputs").join(format!("{stem}_{}.glb", settings.seed));
    #[cfg(test)]
    if INSTALLED_FOR_TEST.get().is_some() {
        let weights = base_dir().join("Pixal3D-master").join("weights");
        RUNS_FOR_TEST.with_borrow_mut(|runs| runs.push(run_args(&img, &out, &weights, &settings)));
        return;
    }

    let (tx, rx) = mpsc::channel();
    state.rx = Some(rx);
    state.running = true;
    state.status = match &host {
        Some((_, name, _)) => format!("Generating 3D on {name}…"),
        None => "Generating 3D…".into(),
    };
    state.status_err = false;
    state.log.clear();

    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let ok = if let Some((peer, name, _)) = host {
            remote::run_on_host(&peer, &name, &img, &settings, &out, &tx, &ctx)
        } else {
            let ok = run_here(&img, &settings, &out, &token, &tx, &ctx, &AtomicBool::new(false));
            let (last, status) = if ok {
                (format!("== Done. GLB saved to {}", out.display()), "3D generated")
            } else {
                ("== Generation failed — see errors above.".into(), "Generation failed — see log")
            };
            let _ = tx.send(RunnerMsg::Line(last));
            if ok {
                let _ = tx.send(RunnerMsg::Output(out));
            }
            let _ = tx.send(RunnerMsg::Status(status.into()));
            ok
        };
        let _ = tx.send(RunnerMsg::Done(ok));
        ctx.request_repaint();
    });
}

/// A run is going on this PC: its own, or a Link device's. (Two at once don't
/// fit on a graphics card.)
static RUN_GOING: AtomicBool = AtomicBool::new(false);

/// Run Pixal3D on `img` on this PC ([`RUNNER_PY`]), writing the GLB to `out`,
/// with its output streamed to the log; stopped when `cancel` turns true. True
/// when the model is there. `ATTN_BACKEND=sdpa` avoids the flash-attn
/// dependency.
fn run_here(
    img: &Path,
    settings: &RunSettings,
    out: &Path,
    token: &str,
    tx: &mpsc::Sender<RunnerMsg>,
    ctx: &egui::Context,
    cancel: &AtomicBool,
) -> bool {
    let send = |line: String| {
        let _ = tx.send(RunnerMsg::Line(line));
        ctx.request_repaint();
    };
    if RUN_GOING.swap(true, Ordering::SeqCst) {
        send("ERROR: this PC is already making a 3D model — try again when it finishes.".into());
        return false;
    }
    struct Over;
    impl Drop for Over {
        fn drop(&mut self) {
            RUN_GOING.store(false, Ordering::SeqCst);
        }
    }
    let _over = Over;

    send(format!("Generating 3D from {}", img.display()));
    send(format!("Output: {}", out.display()));
    let base = base_dir();
    let src = base.join("Pixal3D-master");
    let runner = base.join("run_pixal3d.py");
    if let Some(dir) = out.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Err(e) = std::fs::write(&runner, RUNNER_PY) {
        send(format!("ERROR: could not start: {e}"));
        return false;
    }
    let mut args = vec![runner.to_string_lossy().into_owned()];
    args.extend(run_args(img, out, &src.join("weights"), settings));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut env: Vec<(&str, &str)> = vec![("ATTN_BACKEND", "sdpa")];
    if !token.is_empty() {
        env.push(("HF_TOKEN", token));
    }
    run_until(cancel, tx, ctx, &src, &python_in(&base).to_string_lossy(), &args, &env)
}

// --- Real setup pipeline ---------------------------------------------------

/// Standalone Python (astral-sh/python-build-standalone), pinned to a verified
/// release. The "install_only" tarball extracts to a `python/` dir with pip.
const PY_TAG: &str = "20260602";
const PY_VER: &str = "3.12.13";
/// Pixal3D source (GitHub zip — extracts to `Pixal3D-master/`).
const SRC_ZIP: &str = "https://github.com/TencentARC/Pixal3D/archive/refs/heads/master.zip";
/// PyTorch CUDA wheel index. cu128 (PyTorch 2.7+) is required for Blackwell
/// (RTX 50-series, sm_120); older cu124 maxes out at sm_90.
const TORCH_INDEX: &str = "https://download.pytorch.org/whl/cu128";
/// utils3d wheel required by Pixal3D (per its README).
const UTILS3D_WHL: &str =
    "https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl";

/// MoGe (the depth model's code) as Pixal3D's requirements ask for it — whatever
/// its newest is — and its last commit before version 3 (August 2026). That one
/// needs a newer trimesh than the one Pixal3D pins, so pip refused the whole list
/// and nothing on it was installed.
const MOGE_NEWEST: &str = "git+https://github.com/microsoft/MoGe.git";
const MOGE_PINNED: &str = "git+https://github.com/microsoft/MoGe.git@925b8ed835a7a9cdb7578ba15c658a0afc969030";

/// Pixal3D's `requirements` with MoGe pinned; `None` if there's nothing to change.
fn pin_moge(requirements: &str) -> Option<String> {
    let newest = |line: &&str| line.trim() == MOGE_NEWEST;
    requirements.lines().find(newest)?;
    let pinned = requirements.lines().map(|line| if newest(&line) { MOGE_PINNED } else { line });
    Some(pinned.collect::<Vec<_>>().join("\n") + "\n")
}

/// A wheel of PozzettiAndrea/cuda-wheels — where the official ComfyUI installer
/// gets its own — matched to Python 3.12 + torch 2.8 + cu128. Prebuilt = no local
/// CUDA compile. `%2B` is the URL-encoded `+` local-version separator.
fn cuda_wheel(package: &str, version: &str) -> String {
    let platform = match package {
        _ if cfg!(windows) => "win_amd64",
        "cumesh_vb" => "manylinux_2_35_x86_64",
        _ => "manylinux_2_34_x86_64.manylinux_2_35_x86_64",
    };
    format!(
        "https://github.com/PozzettiAndrea/cuda-wheels/releases/download/{package}-latest/\
         {package}-{version}%2Bcu128torch2.8-cp312-cp312-{platform}.whl"
    )
}

/// What Pixal3D can't do without: its CUDA kernels (cumesh, o_voxel, drtk,
/// flex_gemm), and nvdiffrast, which its GLB exporter draws with.
fn cuda_kernel_wheels() -> [String; 5] {
    [
        cuda_wheel("flex_gemm_ap", "1.0.0"),
        cuda_wheel("cumesh_vb", "1.0"),
        cuda_wheel("o_voxel_vb_ap", "0.0.1"),
        cuda_wheel("drtk", "0.1.0"),
        cuda_wheel("nvdiffrast", "0.4.0"),
    ]
}

/// NATTEN, for the NAF upsampler (finer picture features; [`NAF_PATCH_PY`]
/// does without).
fn natten_wheel() -> String {
    cuda_wheel("natten", "0.21.6")
}

/// Python patch: make the NAF upsampler fall back to the low-res projection when
/// NATTEN is unavailable (its wheel didn't install), so inference runs.
/// Run as `python patch_naf.py <image_conditioned_proj.py>`. Idempotent.
const NAF_PATCH_PY: &str = r#"import io, sys
f = sys.argv[1]
s = io.open(f, encoding='utf-8').read()
changed = False
# Guard: _load_naf returns early (naf_model=None) when NATTEN isn't importable,
# instead of crashing in torch.hub.load -> NAF -> import natten.
g_need = "        if self.naf_model is None:\n            import torch.hub\n"
g_repl = ("        if self.naf_model is None:\n"
"            try:\n"
"                import natten  # NAF load patch\n"
"            except Exception:\n"
"                self.naf_model = None\n"
"                return\n"
"            import torch.hub\n")
if 'NAF load patch' not in s and g_need in s:
    s = s.replace(g_need, g_repl); changed = True
# Forward: reuse the low-res projection for the hr branch when NAF is unavailable.
if 'NAF fallback patch' not in s:
    needle = "            if self.use_naf_upsample:\n                self._load_naf()\n"
    i = s.find(needle)
    if i >= 0:
        endmark = "z_proj = torch.cat([z_proj_lr, z_proj_hr], dim=-1)"
        j = s.find(endmark, i) + len(endmark)
        repl = (
"            if self.use_naf_upsample:  # NAF fallback patch (no NATTEN -> reuse lr)\n"
"                z_proj_hr = z_proj_lr\n"
"                try:\n"
"                    self._load_naf()\n"
"                    lr_features_bchw = z_patchtokens_spatial.permute(0, 3, 1, 2)\n"
"                    hr_features = self.naf_model(image_for_naf, lr_features_bchw, self.naf_target_size)\n"
"                    z_proj_hr = self.proj_grid(hr_features, camera_angle_x, distance, mesh_scale, transform_matrix, BHWC=False)\n"
"                except Exception as _naf_exc:\n"
"                    print('[Pixal3D] NAF unavailable (%s: %s); using lr fallback.' % (type(_naf_exc).__name__, _naf_exc))\n"
"                z_proj = torch.cat([z_proj_lr, z_proj_hr], dim=-1)"
)
        s = s[:i] + repl + s[j:]; changed = True
io.open(f, 'w', encoding='utf-8').write(s)
print('NAF patched OK' if changed else 'NAF already patched')
"#;

pub(crate) fn py_tarball_url() -> String {
    let triple = if cfg!(windows) {
        "x86_64-pc-windows-msvc"
    } else {
        "x86_64-unknown-linux-gnu"
    };
    format!(
        "https://github.com/astral-sh/python-build-standalone/releases/download/{PY_TAG}/\
         cpython-{PY_VER}+{PY_TAG}-{triple}-install_only.tar.gz"
    )
}

/// Spawn the real setup pipeline on a background thread, streaming every line of
/// output to the panel log. Bootstrap steps (Python, source) are fatal; a pip
/// step that fails is logged and the rest still run, so one run shows every error.
fn start_setup(state: &mut Pixal3DState, ctx: &egui::Context) {
    let (tx, rx) = mpsc::channel();
    state.rx = Some(rx);
    state.running = true;
    state.status = "Setting up…".into();
    state.status_err = false;
    state.log.clear();

    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let ok = run_setup(&tx, &ctx);
        let _ = tx.send(RunnerMsg::Done(ok));
        ctx.request_repaint();
    });
}

fn run_setup(tx: &mpsc::Sender<RunnerMsg>, ctx: &egui::Context) -> bool {
    let send = |line: String| {
        let _ = tx.send(RunnerMsg::Line(line));
        ctx.request_repaint();
    };

    let base = base_dir();
    if let Err(e) = std::fs::create_dir_all(&base) {
        send(format!("ERROR: could not create {}: {e}", base.display()));
        return false;
    }
    send(format!("== Install dir: {}", base.display()));
    // (Left by a setup that was cut short.)
    clear_leftovers(&base);

    // Step 1 — standalone Python (fatal if it fails).
    let py = python_in(&base);
    if py.exists() {
        send("== Python already present, skipping download".into());
    } else {
        send("== [1/6] Downloading standalone Python…".into());
        let tarball = base.join("python.tar.gz");
        if let Err(e) = download(&py_tarball_url(), &tarball, tx, ctx) {
            send(format!("ERROR: Python download failed: {e}"));
            return false;
        }
        send("== Extracting Python…".into());
        if !run_streamed(tx, ctx, &base, "tar", &["-xzf", "python.tar.gz"], &[]) {
            send("ERROR: failed to extract Python".into());
            return false;
        }
        let _ = std::fs::remove_file(&tarball);
    }
    if !run_streamed(tx, ctx, &base, py.to_str().unwrap_or("python"), &["--version"], &[]) {
        send("ERROR: standalone Python is not runnable".into());
        return false;
    }
    let py = py.to_string_lossy().to_string();

    // Step 2 — Pixal3D source (fatal if it fails).
    let src = base.join("Pixal3D-master");
    if src.join("requirements.txt").exists() {
        send("== Source already present, skipping download".into());
    } else {
        send("== [2/6] Downloading Pixal3D source…".into());
        let zip = base.join("src.zip");
        if let Err(e) = download(SRC_ZIP, &zip, tx, ctx) {
            send(format!("ERROR: source download failed: {e}"));
            return false;
        }
        send("== Extracting source…".into());
        if let Err(e) = unzip(&zip, &base) {
            send(format!("ERROR: failed to extract source: {e}"));
            return false;
        }
        let _ = std::fs::remove_file(&zip);
    }

    // Patch the NAF upsampler to fall back to low-res features when NATTEN is
    // unavailable, so inference runs without it.
    send("== Patching NAF for no-NATTEN fallback".into());
    let patch_py = base.join("patch_naf.py");
    let icp = base
        .join("Pixal3D-master")
        .join("pixal3d")
        .join("trainers")
        .join("flow_matching")
        .join("mixins")
        .join("image_conditioned_proj.py");
    if std::fs::write(&patch_py, NAF_PATCH_PY).is_ok() {
        let patch_s = patch_py.to_string_lossy().to_string();
        let icp_s = icp.to_string_lossy().to_string();
        run_streamed(tx, ctx, &base, &py, &[&patch_s, &icp_s], &[]);
    }

    // Embed PNG textures in the exported GLB instead of WebP: the in-app 3D
    // viewer (three-d) can't decode the glTF EXT_texture_webp extension, so a
    // WebP-textured model would render untextured. PNG is a bit larger but
    // universally readable.
    let inf = src.join("inference.py");
    if let Ok(s) = std::fs::read_to_string(&inf) {
        let s2 = s.replace("extension_webp=True", "extension_webp=False");
        if s2 != s && std::fs::write(&inf, s2).is_ok() {
            send("== Set GLB export to PNG textures (in-app viewer can't read WebP)".into());
        }
    }

    let list = src.join("requirements.txt");
    if let Some(pinned) = std::fs::read_to_string(&list).ok().and_then(|s| pin_moge(&s))
        && std::fs::write(&list, pinned).is_ok()
    {
        send("== Set MoGe to the version Pixal3D was made with".into());
    }

    let src = src.to_string_lossy().to_string();

    // Steps 3–6 — pip installs (best-effort: log failures, keep going so the user
    // sees every error in one run). `required` steps mark the run failed; the
    // others only warn: Pixal3D runs without them.
    let mut core_ok = true;
    let mut step = |label: &str, args: &[&str], env: &[(&str, &str)], required: bool| {
        send(format!("== {label}"));
        // They're all downloads: retry through dropped connections (pip's
        // wheel cache makes a retry cheap).
        let attempts = 3;
        let mut ok = false;
        for attempt in 1..=attempts {
            if run_streamed(tx, ctx, &base, &py, args, env) {
                ok = true;
                break;
            }
            if attempt < attempts {
                send(format!(
                    "== Install hiccup (usually a dropped connection) — retrying, attempt {}/{attempts}…",
                    attempt + 1
                ));
                std::thread::sleep(std::time::Duration::from_secs(5));
            }
        }
        if !ok {
            send(format!("WARNING: step failed: {label}"));
            if required {
                core_ok = false;
            }
        }
    };

    step("[3/6] Upgrading pip", &["-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], &[], true);
    step(
        "[3/6] Installing PyTorch 2.8 (CUDA 12.8)",
        &["-m", "pip", "install", "--upgrade", "torch==2.8.0", "torchvision", "--index-url", TORCH_INDEX],
        &[],
        true,
    );
    step(
        "[4/6] Installing Pixal3D requirements",
        &["-m", "pip", "install", "-r", &format!("{src}/requirements.txt")],
        &[],
        true,
    );
    // Extra deps not pinned in requirements.txt but needed at runtime (e.g. the
    // BiRefNet remote modeling code imports einops).
    step("[4/6] Installing extra deps (einops)", &["-m", "pip", "install", "einops"], &[], true);
    step("[5/6] Installing utils3d", &["-m", "pip", "install", UTILS3D_WHL], &[], true);

    // Pixal3D's prebuilt CUDA kernels and nvdiffrast. `--no-deps` so pip doesn't
    // try to swap the pinned cu128 torch for a PyPI build.
    let wheels = cuda_kernel_wheels();
    let mut wheel_args: Vec<&str> = vec!["-m", "pip", "install", "--no-deps"];
    wheel_args.extend(wheels.iter().map(String::as_str));
    step("[5/6] Installing Pixal3D CUDA kernels and nvdiffrast", &wheel_args, &[], true);
    step(
        "[5/6] Installing NATTEN (finer detail from the picture)",
        &["-m", "pip", "install", "--no-deps", &natten_wheel()],
        &[],
        false,
    );

    // Triton — the kernels' triton path needs it. Windows uses the triton-windows
    // build; Linux uses upstream triton.
    let triton_pkg = if cfg!(windows) { "triton-windows" } else { "triton" };
    step("[5/6] Installing Triton", &["-m", "pip", "install", triton_pkg], &[], true);

    // Alias shims: the wheels install as cumesh_vb / o_voxel_vb_ap / flex_gemm_ap,
    // but Pixal3D imports them as cumesh / o_voxel / flex_gemm.
    send("== Creating kernel import aliases (cumesh, o_voxel, flex_gemm)".into());
    if let Err(e) = write_kernel_shims(&base) {
        send(format!("WARNING: could not create import aliases: {e}"));
    }

    // GLB export needs o_voxel.postprocess (TRELLIS.2's texture-baking GLB
    // exporter), which the prebuilt o_voxel *kernel* wheel doesn't ship. Without
    // it, generation runs but fails at the final "Extracting GLB" step.
    send("== Adding o_voxel.postprocess (the GLB exporter) to the kernel package".into());
    if let Err(e) = vendor_o_voxel_postprocess(&base, tx, ctx) {
        send(format!("WARNING: could not add o_voxel.postprocess: {e}"));
    }

    step("[6/6] Installing huggingface_hub", &["-m", "pip", "install", "huggingface_hub"], &[], true);
    let dl = format!(
        "from huggingface_hub import snapshot_download; \
         snapshot_download('TencentARC/Pixal3D', local_dir=r'{src}/weights')"
    );
    step("[6/6] Downloading model weights", &["-c", &dl], &[], true);

    // Swap the gated background-removal model (briaai/RMBG-2.0) for the open,
    // non-gated ZhengPeng7/BiRefNet so that piece needs no Hugging Face login.
    // (DINOv3, the image encoder, is gated by Meta and has no open swap — it
    // still needs a one-time token, then caches locally.)
    let pj = base.join("Pixal3D-master").join("weights").join("pipeline.json");
    if let Ok(s) = std::fs::read_to_string(&pj) {
        let s2 = s.replace("briaai/RMBG-2.0", "ZhengPeng7/BiRefNet");
        if s2 != s && std::fs::write(&pj, s2).is_ok() {
            send("== Set background-removal model to open ZhengPeng7/BiRefNet".into());
        }
    }

    if core_ok {
        clear_leftovers(&base);
        send("== Install + weights complete.".into());
        let _ = tx.send(RunnerMsg::Status("Requirements installed".into()));
    } else {
        send("== Setup failed — see the errors above.".into());
        let _ = tx.send(RunnerMsg::Status("Setup failed — see log".into()));
    }
    core_ok
}

/// Run a command in `cwd`, streaming stdout+stderr line-by-line to the log.
/// What it downloads or puts aside stays in Pixal3D's folder ([`own_folders`]).
/// Returns true on a zero exit status.
fn run_streamed(
    tx: &mpsc::Sender<RunnerMsg>,
    ctx: &egui::Context,
    cwd: &Path,
    program: &str,
    args: &[&str],
    env: &[(&str, &str)],
) -> bool {
    run_until(&AtomicBool::new(false), tx, ctx, cwd, program, args, env)
}

/// [`run_streamed`], stopping the command (and what it started) once `cancel`
/// turns true: then false.
fn run_until(
    cancel: &AtomicBool,
    tx: &mpsc::Sender<RunnerMsg>,
    ctx: &egui::Context,
    cwd: &Path,
    program: &str,
    args: &[&str],
    env: &[(&str, &str)],
) -> bool {
    use std::io::{BufRead, BufReader, Read};
    use std::process::{Command, Stdio};

    let _ = tx.send(RunnerMsg::Line(format!("$ {program} {}", args.join(" "))));
    ctx.request_repaint();

    // Make sure this child (and anything it spawns) is bound to the app's
    // lifetime, so closing Clarity_TagFlow can't orphan a running Python/CUDA job.
    #[cfg(windows)]
    ensure_kill_on_exit_job();

    let mut cmd = Command::new(program);
    cmd.args(args).current_dir(cwd).stdout(Stdio::piped()).stderr(Stdio::piped());
    let base = base_dir();
    // (A temp folder that isn't there is passed over for another.)
    let _ = std::fs::create_dir_all(base.join("tmp"));
    cmd.envs(own_folders(&base)).envs(env.iter().copied());
    hide_window(&mut cmd);
    kill_on_parent_exit(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = tx.send(RunnerMsg::Line(format!("ERROR: cannot run {program}: {e}")));
            ctx.request_repaint();
            return false;
        }
    };

    // Its output is read on threads of its own; this one waits for the end.
    let read = |out: Option<Box<dyn Read + Send>>| {
        let (tx, ctx) = (tx.clone(), ctx.clone());
        out.map(|out| {
            std::thread::spawn(move || {
                for line in BufReader::new(out).lines().map_while(Result::ok) {
                    let _ = tx.send(RunnerMsg::Line(line));
                    ctx.request_repaint();
                }
            })
        })
    };
    let readers = [
        read(child.stdout.take().map(|out| Box::new(out) as Box<dyn Read + Send>)),
        read(child.stderr.take().map(|err| Box::new(err) as Box<dyn Read + Send>)),
    ];
    let ok = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.success(),
            Ok(None) if cancel.load(Ordering::SeqCst) => {
                crate::train::krea2::kill_tree(&mut child);
                let _ = tx.send(RunnerMsg::Line("== Stopped".into()));
                break false;
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(50)),
            Err(_) => break false,
        }
    };
    for reader in readers.into_iter().flatten() {
        let _ = reader.join();
    }
    ok
}

/// Stream a URL to `dest` through the shared resumable downloader (net.rs:
/// `.part` temp, retry with backoff, Range resume), logging periodic progress.
fn download(url: &str, dest: &Path, tx: &mpsc::Sender<RunnerMsg>, ctx: &egui::Context) -> Result<(), String> {
    let mut last_pct = 0u64;
    crate::net::download(url, dest, "", &mut |note| match note {
        crate::net::Note::Progress { got, total } => {
            if let Some(pct) = (got * 100).checked_div(total)
                && pct >= last_pct + 5
            {
                last_pct = pct;
                let _ = tx.send(RunnerMsg::Line(format!(
                    "   {pct}%  ({:.1}/{:.1} MB)",
                    got as f64 / 1e6,
                    total as f64 / 1e6
                )));
                ctx.request_repaint();
            }
        }
        crate::net::Note::Retry { attempt, of, err } => {
            let _ = tx.send(RunnerMsg::Line(format!(
                "   connection dropped ({err}) — retry {}/{}",
                attempt - 1,
                of - 1
            )));
            ctx.request_repaint();
        }
    })
}

/// Create alias shim packages so Pixal3D's `import cumesh` / `o_voxel` /
/// `flex_gemm` resolve to the installed `*_vb` / `*_ap` wheels.
fn write_kernel_shims(base: &Path) -> std::io::Result<()> {
    let site = site_packages(base);
    for (alias, target) in [
        ("cumesh", "cumesh_vb"),
        ("o_voxel", "o_voxel_vb_ap"),
        ("flex_gemm", "flex_gemm_ap"),
    ] {
        let dir = site.join(alias);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("__init__.py"),
            format!("import sys\nimport {target} as _m\nsys.modules[__name__] = _m\n"),
        )?;
    }
    Ok(())
}

/// Vendor TRELLIS.2's `o_voxel.postprocess` (the GLB exporter, `to_glb`) onto the
/// installed `o_voxel_vb_ap` kernel package, which ships only the CUDA kernels
/// (`convert` / `io` / `serialize`) and omits the pure-Python postprocess module.
/// Drops `postprocess.py` into the package and rewrites its `__init__.py` to
/// expose it, so `import o_voxel; o_voxel.postprocess.to_glb(...)` resolves.
fn vendor_o_voxel_postprocess(base: &Path, tx: &mpsc::Sender<RunnerMsg>, ctx: &egui::Context) -> Result<(), String> {
    let site = site_packages(base);
    let pkg = site.join("o_voxel_vb_ap");
    if !pkg.exists() {
        return Err("o_voxel_vb_ap is not installed".into());
    }

    // postprocess.py from TRELLIS.2 (the upstream o_voxel source).
    const PP_URL: &str =
        "https://raw.githubusercontent.com/microsoft/TRELLIS.2/main/o-voxel/o_voxel/postprocess.py";
    download(PP_URL, &pkg.join("postprocess.py"), tx, ctx)?;

    // Rewrite __init__.py so `import o_voxel` also imports postprocess. Guard that
    // import: a missing nvdiffrast must not break the (working)
    // sampling stages — it then fails later at to_glb with a clear nvdiffrast
    // error instead of crashing the whole run at `import o_voxel`.
    let init_body = "from . import (\n    convert,\n    io,\n    serialize,\n)\n\
        try:\n    from . import postprocess  # GLB exporter (needs nvdiffrast)\n\
        except Exception as _e:\n    import sys as _sys\n\
        \x20\x20\x20\x20print('[Pixal3D] o_voxel.postprocess unavailable: %r' % (_e,), file=_sys.stderr)\n";
    std::fs::write(pkg.join("__init__.py"), init_body).map_err(|e| e.to_string())?;
    Ok(())
}

/// Extract a zip archive into `dest_dir` using the `zip` crate.
fn unzip(zip_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let file = std::fs::File::open(zip_path).map_err(|e| e.to_string())?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        let Some(rel) = entry.enclosed_name() else { continue };
        let out_path = dest_dir.join(rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path).map_err(|e| e.to_string())?;
        } else {
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut out = std::fs::File::create(&out_path).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

// --- Hugging Face token persistence ----------------------------------------
//
// Stored encrypted at rest (DPAPI on Windows, via src/secret.rs — same scheme as
// the Gelbooru API key) so it isn't kept as plaintext and survives restarts.

fn hf_token_path() -> std::path::PathBuf {
    crate::tagger::models_root().join("pixal3d").join("hf_token.dat")
}

/// Load the saved HF token (decrypted). Returns "" if none is stored or it was
/// protected by a different user/machine.
pub(crate) fn load_hf_token() -> String {
    std::fs::read_to_string(hf_token_path())
        .ok()
        .map(|s| crate::secret::unprotect(s.trim()))
        .unwrap_or_default()
}

/// Save the HF token, encrypted. An empty token removes the stored file.
pub(crate) fn save_hf_token(token: &str) {
    let path = hf_token_path();
    let trimmed = token.trim();
    if trimmed.is_empty() {
        let _ = std::fs::remove_file(&path);
        return;
    }
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    // Owner-only on Linux/macOS, where `protect` is just obfuscation.
    let _ = crate::secret::write_private(&path, crate::secret::protect(trimmed));
}

/// On Windows, don't pop a console window for each spawned child process.
#[cfg(windows)]
pub(crate) fn hide_window(cmd: &mut std::process::Command) {
    use std::os::windows::process::CommandExt;
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
}
#[cfg(not(windows))]
pub(crate) fn hide_window(_cmd: &mut std::process::Command) {}

/// Tie every process this module spawns to the app's lifetime, so closing
/// Clarity_TagFlow (or it crashing) can never leave an orphaned Python/CUDA job
/// running. Pixal3D inference holds gigabytes of GPU + system memory; without
/// this, closing the app mid-generation leaks it all until the machine falls over.
///
/// Windows: assign the *current* process to a Job Object flagged
/// `KILL_ON_JOB_CLOSE`. Child processes spawned afterwards inherit the job, so
/// when the app's last handle to the job closes — on a clean exit OR a crash, the
/// OS tears down the handle table either way — the whole job tree (the Python
/// child and all its worker grandchildren) is terminated. Runs once; the job
/// handle is intentionally never closed so it stays open for the process lifetime.
#[cfg(windows)]
pub(crate) fn ensure_kill_on_exit_job() {
    use std::ffi::c_void;
    use std::sync::Once;

    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        type Handle = *mut c_void;
        const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
        const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
        // Lets a process started with CREATE_BREAKAWAY_FROM_JOB leave the job:
        // Link's background host must outlive the app (src/link/background.rs).
        // Everything else spawned stays in it.
        const JOB_OBJECT_LIMIT_BREAKAWAY_OK: u32 = 0x0000_0800;

        #[repr(C)]
        struct BasicLimit {
            per_process_user_time_limit: i64,
            per_job_user_time_limit: i64,
            limit_flags: u32,
            minimum_working_set_size: usize,
            maximum_working_set_size: usize,
            active_process_limit: u32,
            affinity: usize,
            priority_class: u32,
            scheduling_class: u32,
        }
        #[repr(C)]
        struct IoCounters {
            read_op: u64,
            write_op: u64,
            other_op: u64,
            read_xfer: u64,
            write_xfer: u64,
            other_xfer: u64,
        }
        #[repr(C)]
        struct ExtendedLimit {
            basic: BasicLimit,
            io: IoCounters,
            process_memory_limit: usize,
            job_memory_limit: usize,
            peak_process_memory_used: usize,
            peak_job_memory_used: usize,
        }

        // SAFETY: standard kernel32 Job Object signatures; all pointers below are
        // valid for the duration of each call.
        unsafe extern "system" {
            fn CreateJobObjectW(attrs: *mut c_void, name: *const u16) -> Handle;
            fn SetInformationJobObject(job: Handle, class: i32, info: *const c_void, len: u32) -> i32;
            fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
            fn GetCurrentProcess() -> Handle;
        }

        unsafe {
            let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
            if job.is_null() {
                return;
            }
            let mut info: ExtendedLimit = std::mem::zeroed();
            info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
            SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                std::ptr::addr_of!(info) as *const c_void,
                std::mem::size_of::<ExtendedLimit>() as u32,
            );
            // If the app is already inside a no-breakaway job this can fail; in
            // that case we simply degrade to the prior (unprotected) behaviour.
            AssignProcessToJobObject(job, GetCurrentProcess());
            // `job` is deliberately not closed — its open handle is what ties the
            // job's lifetime (and the kill-on-close trigger) to this process.
        }
    });
}

/// Linux: best-effort — ask the kernel to SIGKILL the child if the spawning
/// process dies (`PR_SET_PDEATHSIG`), so a closed/crashed app doesn't orphan the
/// Python inference child. Set in the child via `pre_exec` (post-fork).
///
/// The signal actually fires when the *thread* that spawned the child exits,
/// not the whole process — fine for a child its spawning thread waits on (as
/// `run_streamed` does), but one that must outlive that thread has to go
/// through [`spawn_app_lifetime`].
#[cfg(target_os = "linux")]
pub(crate) fn kill_on_parent_exit(cmd: &mut std::process::Command) {
    use std::os::unix::process::CommandExt;
    // SAFETY: prctl is async-signal-safe, which is all pre_exec permits.
    unsafe {
        cmd.pre_exec(|| {
            unsafe extern "C" {
                fn prctl(option: i32, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> i32;
            }
            const PR_SET_PDEATHSIG: i32 = 1;
            const SIGKILL: usize = 9;
            prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0);
            Ok(())
        });
    }
}
#[cfg(not(target_os = "linux"))]
pub(crate) fn kill_on_parent_exit(_cmd: &mut std::process::Command) {}

/// Spawn a child that outlives the calling thread (the shared ComfyUI server,
/// launched from a short-lived job thread) yet still dies with the app. On
/// Linux, [`kill_on_parent_exit`]'s signal follows the spawning *thread*, so a
/// server spawned from a job thread was SIGKILLed the moment that job ended —
/// every generation cold-started ComfyUI. Spawning from one thread that lives
/// as long as the process keeps the signal for the app closing or crashing.
#[cfg(target_os = "linux")]
pub(crate) fn spawn_app_lifetime(cmd: std::process::Command) -> std::io::Result<std::process::Child> {
    use std::process::{Child, Command};
    use std::sync::OnceLock;
    use std::sync::mpsc::{Sender, channel};

    type Request = (Command, Sender<std::io::Result<Child>>);
    static SPAWNER: OnceLock<Option<Sender<Request>>> = OnceLock::new();
    let spawner = SPAWNER.get_or_init(|| {
        let (tx, rx) = channel::<Request>();
        // Never returns: the static keeps a Sender alive for the whole process.
        std::thread::Builder::new()
            .name("app-lifetime-spawner".into())
            .spawn(move || {
                for (mut cmd, reply) in rx {
                    kill_on_parent_exit(&mut cmd);
                    let _ = reply.send(cmd.spawn());
                }
            })
            .ok()
            .map(|_| tx)
    });
    let Some(spawner) = spawner else {
        // The thread couldn't be created: spawn here, without the death signal,
        // rather than not at all.
        let mut cmd = cmd;
        return cmd.spawn();
    };
    let gone = || std::io::Error::other("child spawner thread stopped");
    let (reply_tx, reply_rx) = channel();
    spawner.send((cmd, reply_tx)).map_err(|_| gone())?;
    reply_rx.recv().map_err(|_| gone())?
}
#[cfg(not(target_os = "linux"))]
pub(crate) fn spawn_app_lifetime(mut cmd: std::process::Command) -> std::io::Result<std::process::Child> {
    // Windows ties children to the app through the kill-on-close job object
    // (ensure_kill_on_exit_job), whichever thread spawns them.
    cmd.spawn()
}
