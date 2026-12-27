//! The black hole backdrop (Settings → Appearance, for the Glass themes): a
//! black hole in front of the stars, bending the light around it, with a disk
//! of glowing gas turning about it.
//!
//! **How.** The picture is worked out on the GPU, a ray per pixel: each is
//! followed step by step past the hole, pulled in as light is by a black hole
//! that doesn't spin, and picks up the gas wherever it crosses the disk's
//! plane. That is where the look comes from — the ring over the top is the far
//! side of the disk, seen bent over the hole, and the side coming toward the
//! viewer is brighter.
//!
//! That's far more work than the rest of the window, so it isn't done for
//! every pixel of every frame: the scene is drawn into a texture of its own,
//! about a million pixels at most and some 30 times a second, and the window
//! shows that. How long the GPU takes is measured, and the picture gets
//! coarser (and then slower) where it would take more than a small share of
//! the GPU's time ([`Pace`]). It stands still while the GPU has other work
//! ([`set_mood`]), and nothing is drawn while the window can't be seen.
//!
//! Where the GPU can't run the shader, [`paint`] says so and the backdrop
//! falls back to the starfield.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use eframe::egui::{self, Color32, Rect};
use glow::HasContext as _;

/// The GPU has other work (images being made, a LoRA in training): the hole
/// slows to a stop and leaves the GPU to it.
static STILL: AtomicBool = AtomicBool::new(false);
/// There's text right on the backdrop (the AI chat): it's dimmed.
static QUIET: AtomicBool = AtomicBool::new(false);
/// The shader doesn't run on this GPU.
static FAILED: AtomicBool = AtomicBool::new(false);

/// How the hole should behave right now; pushed every frame.
pub fn set_mood(still: bool, quiet: bool) {
    STILL.store(still, Ordering::Relaxed);
    QUIET.store(quiet, Ordering::Relaxed);
}

/// Whether the GPU turned out not to be able to draw it.
pub fn failed() -> bool {
    FAILED.load(Ordering::Relaxed)
}

/// How much of the scene is left where text is right on it.
const DIMMED: f32 = 0.35;
/// Seconds it takes to slow to a stop, to start again, and to dim.
const EASE: f32 = 0.8;

/// The scene's own time: it stops and starts with the hole.
struct Clock {
    /// egui's time when last asked.
    at: f64,
    time: f64,
    /// The time the picture on show is of: `time`, but only moved on when a
    /// new picture is due.
    shown: f64,
}

static CLOCK: Mutex<Clock> = Mutex::new(Clock { at: 0.0, time: 0.0, shown: 0.0 });

impl Clock {
    /// Move on to egui's time `now`, at `speed` (1 = as usual), with a new
    /// picture every `every` seconds. Asked again at the same `now`, it's the
    /// same picture: the chat's composer paints the backdrop once more.
    /// Returns the time the picture is of, and the seconds until the next.
    fn tick(&mut self, now: f64, speed: f32, every: f64) -> (f64, f64) {
        // (Not across a pause: the window was minimised, say.)
        let passed = (now - self.at).clamp(0.0, 0.1);
        self.at = now;
        let speed = speed as f64;
        self.time += passed * speed;
        // A little early beats a frame late.
        if self.time - self.shown >= every * 0.9 * speed {
            self.shown = self.time;
        }
        (self.shown, every - (self.time - self.shown) / speed.max(0.01))
    }
}

/// Draw the black hole over `full` (the whole window), over the background
/// colour `base`. False if the GPU can't: nothing was drawn.
pub fn paint(ctx: &egui::Context, painter: &egui::Painter, full: Rect, base: Color32) -> bool {
    if FAILED.load(Ordering::Relaxed) {
        return false;
    }
    let speed = 1.0 - ctx.animate_bool_with_time(egui::Id::new("black_hole_still"), STILL.load(Ordering::Relaxed), EASE);
    let quiet = ctx.animate_bool_with_time(egui::Id::new("black_hole_quiet"), QUIET.load(Ordering::Relaxed), EASE);
    let every = lock(&GPU).as_ref().map_or(FRAME, |g| g.pace.every());
    let (now, frame, hidden) = ctx.input(|i| {
        let window = i.viewport();
        (i.time, i.predicted_dt, window.minimized == Some(true) || window.occluded == Some(true))
    });
    let (time, next) = lock(&CLOCK).tick(now, speed, every);
    let scene = Scene::at(time);
    let look = Look { base, strength: 1.0 - quiet * (1.0 - DIMMED) };
    painter.add(egui::PaintCallback {
        rect: full,
        callback: Arc::new(egui_glow::CallbackFn::new(move |info, painter| {
            draw(painter.gl(), &info, &scene, &look);
        })),
    });
    if speed > 0.0 && !hidden {
        // (egui wakes a frame's time earlier than it's asked to: that would
        // be a whole frame for nothing.)
        ctx.request_repaint_after(Duration::from_secs_f64(next.max(0.0) + frame as f64));
    }
    true
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the picture is of, at one moment.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Scene {
    /// How far along each of the two layers of gas is, and which way round it
    /// started. The gas nearer the hole turns faster, which would wind it up
    /// ever tighter: so a layer only lasts [`LAYER`] seconds, and fades out
    /// for one that starts over as it ends.
    gas: [[f32; 2]; 2],
    /// How much of the second layer shows.
    mix: f32,
    /// Where the scene is seen from: round the hole, and above the disk.
    yaw: f32,
    tilt: f32,
}

const LAYER: f64 = 14.0;

impl Scene {
    fn at(time: f64) -> Scene {
        let layer = |time: f64| {
            let turn = (time / LAYER).floor();
            // A different patch of gas each time.
            [(time - turn * LAYER) as f32, (turn * 2.399_963).rem_euclid(std::f64::consts::TAU) as f32]
        };
        let gas = [layer(time), layer(time + LAYER * 0.5)];
        Scene {
            gas,
            mix: (gas[0][0] / LAYER as f32 * 2.0 - 1.0).abs(),
            yaw: (0.5 + time * 0.018).rem_euclid(std::f64::consts::TAU) as f32,
            tilt: (0.17 + 0.06 * (time * 0.045).sin()) as f32,
        }
    }
}

/// How the picture is shown in the window.
struct Look {
    base: Color32,
    strength: f32,
}

/// Seconds from one picture to the next, at best.
const FRAME: f64 = 1.0 / 30.0;
/// The share of the GPU's time the scene may take.
const SHARE: f64 = 0.15;
/// How many pixels the scene is drawn at, from coarse to fine.
const SIZES: [f32; 5] = [150_000.0, 250_000.0, 400_000.0, 650_000.0, 1_000_000.0];

/// How fine the scene is drawn, and how often, by how long it takes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Pace {
    /// Into [`SIZES`].
    size: usize,
    /// Pictures in a row that took too long (above 0), or so little that
    /// there's room for finer ones (below).
    run: i32,
    /// Milliseconds the last ones took.
    took: f64,
}

impl Pace {
    const NEW: Pace = Pace { size: SIZES.len() - 1, run: 0, took: 0.0 };

    /// A picture took the GPU `ms`.
    fn measured(&mut self, ms: f64) {
        self.took = if self.took == 0.0 { ms } else { self.took * 0.8 + ms * 0.2 };
        let most = FRAME * 1000.0 * SHARE;
        // (The next size up takes at most 1.7 times as long: a third of the
        // time leaves room for it, with some to spare.)
        self.run = match () {
            () if ms > most => self.run.max(0) + 1,
            () if ms * 3.0 < most => self.run.min(0) - 1,
            () => 0,
        };
        // Not on a hiccup: the GPU may have been at something else.
        let to = match self.run {
            8.. if self.size > 0 => self.size - 1,
            ..=-150 if self.size + 1 < SIZES.len() => self.size + 1,
            _ => return,
        };
        *self = Pace { size: to, run: 0, took: 0.0 };
    }

    /// Seconds from one picture to the next.
    fn every(&self) -> f64 {
        if self.size > 0 { FRAME } else { (self.took / 1000.0 / SHARE).clamp(FRAME, 0.25) }
    }

    /// The scene's size for a window of `window` pixels: the window's, or as
    /// much of it as the pace allows.
    fn texture(&self, window: [i32; 2]) -> [i32; 2] {
        let [w, h] = window.map(|v| v.max(1) as f32);
        let k = (SIZES[self.size] / (w * h)).sqrt().min(1.0);
        [w, h].map(|v| ((v * k).round() as i32).max(1))
    }
}

/// The GPU side, built on first use.
struct Gpu {
    scene: glow::Program,
    show: glow::Program,
    vao: glow::VertexArray,
    fbo: glow::Framebuffer,
    texture: glow::Texture,
    /// The texture's size, and what it was last drawn with.
    size: [i32; 2],
    drawn: Option<Scene>,
    pace: Pace,
    /// Times the GPU at the scene (where it can be timed); true while a
    /// result is on its way.
    timer: Option<(glow::Query, bool)>,
}

static GPU: Mutex<Option<Gpu>> = Mutex::new(None);

fn draw(gl: &glow::Context, info: &egui::PaintCallbackInfo, scene: &Scene, look: &Look) {
    // Given up earlier this frame (the composer's patch is queued too).
    if FAILED.load(Ordering::Relaxed) {
        return;
    }
    let mut guard = lock(&GPU);
    if guard.is_none() {
        match unsafe { Gpu::new(gl) } {
            Ok(gpu) => *guard = Some(gpu),
            Err(e) => {
                eprintln!("[black hole] the shader isn't available on this GPU ({e}): stars instead");
                FAILED.store(true, Ordering::Relaxed);
                return;
            }
        }
    }
    let Some(gpu) = guard.as_mut() else { return };
    let window = info.viewport_in_pixels();
    if window.width_px <= 0 || window.height_px <= 0 {
        return;
    }
    unsafe {
        gl.bind_vertex_array(Some(gpu.vao));
        gl.active_texture(glow::TEXTURE0);
        gpu.draw_scene(gl, scene, [window.width_px, window.height_px]);
        // The scene's drawing had a viewport of its own.
        gl.viewport(window.left_px, window.from_bottom_px, window.width_px, window.height_px);
        gpu.show(gl, look);
        gl.bind_vertex_array(None);
        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.use_program(None);
    }
}

impl Gpu {
    unsafe fn new(gl: &glow::Context) -> Result<Gpu, String> {
        unsafe {
            let scene = crate::liquid_glass::program(gl, VERTEX, SCENE)?;
            let show = crate::liquid_glass::program(gl, VERTEX, SHOW)?;
            let texture = gl.create_texture()?;
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            for (name, value) in [
                (glow::TEXTURE_MIN_FILTER, glow::LINEAR),
                (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
                (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
                (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
            ] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, name, value as i32);
            }
            gl.bind_texture(glow::TEXTURE_2D, None);
            // Part of OpenGL from 3.3, an extension before.
            let version = gl.version();
            let timed = !version.is_embedded
                && ((version.major, version.minor) >= (3, 3)
                    || gl.supported_extensions().contains("GL_ARB_timer_query"));
            Ok(Gpu {
                scene,
                show,
                vao: gl.create_vertex_array()?,
                fbo: gl.create_framebuffer()?,
                texture,
                size: [0, 0],
                drawn: None,
                pace: Pace::NEW,
                timer: if timed { gl.create_query().ok().map(|q| (q, false)) } else { None },
            })
        }
    }

    /// Draw the scene into its texture, unless it's in there already.
    unsafe fn draw_scene(&mut self, gl: &glow::Context, scene: &Scene, window: [i32; 2]) {
        unsafe {
            if let Some((query, waiting)) = &mut self.timer
                && *waiting
                && gl.get_query_parameter_u32(*query, glow::QUERY_RESULT_AVAILABLE) != 0
            {
                *waiting = false;
                self.pace.measured(gl.get_query_parameter_u64(*query, glow::QUERY_RESULT) as f64 / 1e6);
            }
            let size = self.pace.texture(window);
            if self.drawn == Some(*scene) && self.size == size {
                return;
            }
            gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
            if self.size != size {
                gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RGBA8 as i32,
                    size[0],
                    size[1],
                    0,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(None),
                );
                self.size = size;
            }
            gl.bind_texture(glow::TEXTURE_2D, None);
            let before = gl.get_parameter_framebuffer(glow::DRAW_FRAMEBUFFER_BINDING);
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(self.fbo));
            gl.framebuffer_texture_2d(
                glow::DRAW_FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(self.texture),
                0,
            );
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            gl.viewport(0, 0, size[0], size[1]);
            gl.use_program(Some(self.scene));
            let at = |name: &str| gl.get_uniform_location(self.scene, name);
            let [a, b] = scene.gas;
            gl.uniform_1_f32(at("u_aspect").as_ref(), window[0] as f32 / window[1] as f32);
            gl.uniform_4_f32(at("u_gas").as_ref(), a[0], a[1], b[0], b[1]);
            gl.uniform_1_f32(at("u_mix").as_ref(), scene.mix);
            gl.uniform_2_f32(at("u_from").as_ref(), scene.yaw, scene.tilt);
            let time = self.timer.as_mut().filter(|(_, waiting)| !waiting);
            if let Some((query, _)) = &time {
                gl.begin_query(glow::TIME_ELAPSED, *query);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            if let Some((_, waiting)) = time {
                gl.end_query(glow::TIME_ELAPSED);
                *waiting = true;
            }
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, before);
            gl.enable(glow::BLEND);
            gl.enable(glow::SCISSOR_TEST);
            self.drawn = Some(*scene);
        }
    }

    /// Show it, over the whole viewport.
    unsafe fn show(&self, gl: &glow::Context, look: &Look) {
        unsafe {
            gl.use_program(Some(self.show));
            gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
            let at = |name: &str| gl.get_uniform_location(self.show, name);
            let [r, g, b, _] = look.base.to_normalized_gamma_f32();
            gl.uniform_1_i32(at("u_scene").as_ref(), 0);
            gl.uniform_4_f32(at("u_look").as_ref(), r, g, b, look.strength);
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
        }
    }
}

/// One triangle covering the viewport.
const VERTEX: &str = r#"
out vec2 v_uv;
void main() {
    vec2 corner = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = corner;
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
"#;

/// The scene: its light, and how much of what's behind it hides (alpha).
/// Lengths are in the hole's own radius (its horizon's).
const SCENE: &str = r#"
in vec2 v_uv;
uniform float u_aspect; // the window's width over its height
uniform vec4 u_gas;     // the two layers of gas: time, turn; time, turn
uniform float u_mix;    // how much of the second shows
uniform vec2 u_from;    // the viewer: round the hole, above the disk
out vec4 o_color;

const float FAR = 20.0;           // the viewer's distance
const float INNER = 2.7;          // the disk's edges
const float OUTER = 9.5;
const float CAUGHT = 2.61;        // light passing nearer than this falls in

float hash(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}

// Smooth noise, 0 to 1.
float noise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    vec2 o = vec2(0.0, 1.0);
    return mix(
        mix(mix(hash(i + o.xxx), hash(i + o.yxx), f.x), mix(hash(i + o.xyx), hash(i + o.yyx), f.x), f.y),
        mix(mix(hash(i + o.xxy), hash(i + o.yxy), f.x), mix(hash(i + o.xyy), hash(i + o.yyy), f.x), f.y),
        f.z);
}

// What's far behind, in direction `d`: stars, and a faint violet haze.
vec3 sky(vec3 d) {
    vec3 light = vec3(0.0);
    for (int k = 0; k < 2; k++) {
        vec3 p = d * (k == 0 ? 85.0 : 140.0);
        vec3 i = floor(p);
        float h = hash(i + float(k) * 17.0);
        float star = step(0.988, h) * smoothstep(0.32, 0.0, length(fract(p) - 0.5));
        light += star * (0.35 + 0.65 * fract(h * 771.0)) * mix(vec3(1.0, 0.78, 0.6), vec3(0.7, 0.82, 1.0), fract(h * 313.0));
    }
    float haze = noise(d * 2.2 + 4.0) * noise(d * 5.0 + 9.0);
    return light + vec3(0.05, 0.035, 0.09) * haze * haze * 1.6;
}

// The gas at `r` from the hole and `a` round it, after turning for `t`: the
// nearer the hole, the faster.
float gas(float r, float a, float t) {
    float q = a - 1.9 * pow(r, -1.5) * t;
    vec2 u = vec2(cos(q), sin(q));
    return noise(vec3(u * 2.2, r * 2.4)) * 0.55 + noise(vec3(u * 5.0, r * 6.0)) * 0.3
        + noise(vec3(u * 11.0, r * 13.0)) * 0.15;
}

// The disk where a ray going along `v` crosses it at `p`: its light, and how
// much of what's behind it hides.
vec4 disk(vec3 p, vec3 v) {
    float r = length(p.xz);
    if (r < INNER || r > OUTER) return vec4(0.0);
    float a = atan(p.z, p.x);
    float n = mix(gas(r, a + u_gas.y, u_gas.x + 20.0), gas(r, a + u_gas.w, u_gas.z + 20.0), u_mix);
    n = smoothstep(0.25, 0.8, n);
    float edge = smoothstep(INNER, INNER + 0.35, r) * (1.0 - smoothstep(OUTER * 0.45, OUTER, r));
    // It circles near the speed of light: the side coming toward the viewer
    // is bluer and brighter. Light climbing away from the hole gets redder.
    float speed = sqrt(0.5 / (r - 1.0)) * 0.95;
    vec3 along = normalize(vec3(-p.z, 0.0, p.x));
    float shift = sqrt(max(1.0 - 1.5 / r, 0.02)) / (1.0 + speed * dot(along, v));
    float heat = pow(INNER / r, 0.8) * shift;
    vec3 color = mix(vec3(0.95, 0.2, 0.03), vec3(1.0, 0.58, 0.2), smoothstep(0.2, 0.65, heat));
    color = mix(color, vec3(1.0, 0.92, 0.82), smoothstep(0.65, 1.35, heat));
    float dense = edge * (0.22 + 0.95 * n);
    return vec4(color * dense * shift * shift * shift * pow(INNER / r, 1.1) * 2.2, clamp(dense * 1.1, 0.0, 0.92));
}

void main() {
    // The whole disk fits, also in a narrow window.
    vec2 u = (v_uv - 0.5) * vec2(u_aspect, 1.0) * max(1.0, 1.5 / u_aspect);
    float cy = cos(u_from.x), sy = sin(u_from.x), cp = cos(u_from.y), sp = sin(u_from.y);
    vec3 p = FAR * vec3(cp * sy, sp, cp * cy);
    vec3 ahead = normalize(-p);
    vec3 right = normalize(cross(ahead, vec3(0.12, 1.0, 0.0)));
    vec3 v = normalize(ahead * 1.25 + right * u.x + cross(right, ahead) * u.y);
    // What a ray keeps all along its way: how hard the hole can turn it.
    vec3 h = cross(p, v);
    float h2 = dot(h, h);
    // (Softened over a pixel: the hole's edge would be jagged.)
    float past = sqrt(h2);
    float open = smoothstep(-1.0, 1.0, (past - CAUGHT) / max(fwidth(past), 1e-5));

    vec3 light = vec3(0.0);
    float through = 1.0; // how much of what's further on still shows
    bool caught = false;
    for (int i = 0; i < 190; i++) {
        float r2 = dot(p, p);
        float r = sqrt(r2);
        if (r < 1.02) { caught = true; break; }
        if (r > FAR + 1.0 && dot(p, v) > 0.0) break;
        // Small steps near the hole and near the disk, long ones elsewhere.
        float dt = clamp(0.1 * (r - 0.82), 0.02, 1.2);
        if (r > 2.5 && r < 11.0) dt = min(dt, max(0.16, abs(p.y) * 0.6));
        v += -1.5 * h2 * p / (r2 * r2 * r) * dt;
        vec3 q = p + v * dt;
        if (p.y * q.y < 0.0) {
            vec4 d = disk(mix(p, q, p.y / (p.y - q.y)), normalize(v));
            light += through * d.rgb;
            through *= 1.0 - d.a;
        }
        // A thin glow above and below the disk.
        float out_r = length(p.xz);
        light += through * dt * vec3(1.0, 0.42, 0.13) * 0.02 * exp(-abs(p.y) * 3.0) * smoothstep(2.2, 3.2, out_r)
            * exp(-(out_r - 3.0) * 0.45);
        p = q;
        if (through < 0.02) break;
    }
    if (!caught && through > 0.02) light += through * open * sky(normalize(v));

    light *= 1.15;
    light = light * (2.51 * light + 0.03) / (light * (2.43 * light + 0.59) + 0.14);
    light = pow(clamp(light, 0.0, 1.0), vec3(0.4545));
    // Bright gas hides what's behind it too, or it would wash out over a pale
    // background colour.
    through *= open * (1.0 - max(light.r, max(light.g, light.b)));
    o_color = vec4(light, 1.0 - through);
}
"#;

/// The scene over the background colour.
const SHOW: &str = r#"
in vec2 v_uv;
uniform sampler2D u_scene;
uniform vec4 u_look; // the background colour; how much of the scene shows
out vec4 o_color;

void main() {
    vec4 s = texture(u_scene, v_uv);
    vec3 c = u_look.rgb * (1.0 - s.a) + s.rgb;
    c = mix(u_look.rgb, c, u_look.a);
    // A grain too fine to see, so the dark glows don't show in bands.
    float grain = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
    o_color = vec4(clamp(c + grain / 255.0, 0.0, 1.0), 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// The scene moves smoothly: each layer of gas starts over only while
    /// it's faded out, and after hours it runs as at the start.
    #[test]
    fn the_gas_starts_over_unseen() {
        for hours in [0.0, 30.0] {
            for i in 0..2000 {
                let t = hours * 3600.0 + i as f64 * 0.033;
                let (a, b) = (Scene::at(t), Scene::at(t + 0.033));
                assert!((0.0..=1.0).contains(&a.mix));
                for (k, shows) in [(0, 1.0 - a.mix), (1, a.mix)] {
                    if b.gas[k][0] < a.gas[k][0] {
                        assert!(shows < 0.01, "layer {k} starts over while {shows} of it shows");
                    } else {
                        assert!((b.gas[k][0] - a.gas[k][0] - 0.033).abs() < 1e-3);
                        assert_eq!(a.gas[k][1], b.gas[k][1]);
                    }
                }
                assert!((b.tilt - a.tilt).abs() < 1e-3);
            }
        }
    }

    /// The clock runs with the window's, at its own speed, and not across a
    /// pause; asked twice in a frame, it's the same picture.
    #[test]
    fn the_clock_stops_and_goes_on() {
        let mut c = Clock { at: 0.0, time: 0.0, shown: 0.0 };
        let mut now = 100.0;
        c.tick(now, 1.0, FRAME);
        let start = c.time;
        for _ in 0..60 {
            now += 1.0 / 60.0;
            let a = c.tick(now, 1.0, FRAME);
            assert_eq!(a, c.tick(now, 1.0, FRAME));
        }
        assert!((c.time - start - 1.0).abs() < 1e-6);
        assert!(c.time - c.shown < FRAME);
        // Stopped.
        let (time, shown) = (c.time, c.tick(now, 0.0, FRAME).0);
        for _ in 0..60 {
            now += 1.0 / 60.0;
            assert_eq!(c.tick(now, 0.0, FRAME).0, shown);
        }
        assert_eq!(c.time, time);
        // Minimised for an hour.
        c.tick(now + 3600.0, 1.0, FRAME);
        assert!(c.time - time <= 0.1 + 1e-9);
    }

    /// At 60 frames a second, a new picture every other one.
    #[test]
    fn a_picture_is_kept_for_a_few_frames() {
        let mut c = Clock { at: 0.0, time: 0.0, shown: 0.0 };
        let pictures: std::collections::BTreeSet<u64> =
            (0..120).map(|i| c.tick(i as f64 / 60.0, 1.0, FRAME).0.to_bits()).collect();
        assert!((55..=61).contains(&pictures.len()), "{}", pictures.len());
    }

    /// With nothing else moving, the window is only drawn when a new picture
    /// is due, 30 times a second.
    #[test]
    fn no_frame_is_drawn_for_nothing() {
        let mut c = Clock { at: 0.0, time: 0.0, shown: 0.0 };
        let (mut now, mut last, mut frames) = (0.0, -1.0, 0);
        while now < 10.0 {
            let (shown, next) = c.tick(now, 1.0, FRAME);
            assert!(shown > last || frames < 2, "the same picture again");
            assert!(next > 0.0 && next <= FRAME, "{next}");
            last = shown;
            now += next;
            frames += 1;
        }
        assert!((295..=305).contains(&frames), "{frames}");
    }

    /// A GPU that's quick at it draws it fine; one that isn't, coarser, and
    /// then less often, so it never takes much of its time. One slow picture
    /// changes nothing.
    #[test]
    fn a_slow_gpu_draws_less() {
        // Milliseconds for a million pixels: a fast card, an older one, two
        // kinds of built-in graphics, and something hopeless.
        for (per_million, size) in [(0.6, 4), (6.0, 3), (18.0, 1), (45.0, 0), (400.0, 0)] {
            let mut pace = Pace::NEW;
            for i in 0..5000 {
                let ms = per_million * SIZES[pace.size] as f64 / 1e6;
                pace.measured(if i % 50 == 20 { ms + 30.0 } else { ms });
            }
            assert_eq!(pace.size, size, "{per_million} ms");
            let ms = per_million * SIZES[pace.size] as f64 / 1e6;
            assert!(pace.every() >= FRAME && pace.every() <= 0.25);
            assert!(ms / 1000.0 / pace.every() <= SHARE * 1.7, "{per_million} ms: {} of its time", ms / 1000.0 / pace.every());
        }
        // One that was busy elsewhere gets its fine picture back.
        let mut pace = Pace::NEW;
        (0..100).for_each(|_| pace.measured(20.0));
        assert_eq!(pace.size, 0);
        (0..1000).for_each(|_| pace.measured(0.5));
        assert_eq!(pace.size, SIZES.len() - 1);
    }

    /// The scene keeps the window's shape, and never has more pixels than
    /// the window.
    #[test]
    fn the_scene_has_the_windows_shape() {
        for window in [[2560, 1600], [920, 460], [700, 1400], [3840, 2160], [300, 200], [1, 1]] {
            for (size, most) in SIZES.into_iter().enumerate() {
                let [w, h] = Pace { size, ..Pace::NEW }.texture(window);
                assert!(w >= 1 && h >= 1 && w <= window[0] && h <= window[1]);
                assert!((w * h) as f32 <= most * 1.01);
                if window[0] > 1 {
                    let (is, was) = (w as f32 / h as f32, window[0] as f32 / window[1] as f32);
                    assert!((is / was - 1.0).abs() < 0.01, "{window:?} {w} {h}");
                }
            }
        }
    }
}
