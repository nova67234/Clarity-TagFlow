//! Apple iOS 26 / macOS Tahoe-style Liquid Glass switch (used in the Liquid
//! Glass theme).
//!
//! At rest the switch is visually quiet: an elongated crisp white capsule
//! nestled inside a rounded track (translucent neutral gray when off, Apple
//! system blue when on). On press, drag, or mid-slide flight the capsule
//! blooms and lifts into a clear, refractive Liquid Glass droplet that bends
//! the track rim beneath it, stretches slightly with velocity, and settles back
//! to a quiet white pill with damped spring physics.
//!
//! Keeps the exact `40 × 22` layout footprint of the standard switch so every
//! row and card in the app adopts it without shifting layout.

use std::f32::consts::{FRAC_PI_2, PI};

use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Stroke, StrokeKind, epaint::RectShape, pos2, vec2};

use crate::theme::is_light;

/// Apple system blue for the active track (slightly brighter on dark glass).
const APPLE_BLUE_DARK: Color32 = Color32::from_rgb(10, 132, 255);
const APPLE_BLUE_DARK_HI: Color32 = Color32::from_rgb(64, 156, 255);
const APPLE_BLUE_LIGHT: Color32 = Color32::from_rgb(0, 122, 255);
const APPLE_BLUE_LIGHT_HI: Color32 = Color32::from_rgb(51, 149, 255);

/// Allocated switch size (matches the standard switch across the app).
pub(super) const SWITCH_SIZE: egui::Vec2 = vec2(40.0, 22.0);
/// Resting Apple pill thumb: elongated capsule inset 2pt inside the 40×22 track.
const KNOB_REST: egui::Vec2 = vec2(22.0, 18.0);
const TRACK_INSET: f32 = 2.0;
/// How much the droplet expands when transforming into Liquid Glass on
/// press/drag/flight (gently straddles the track rim so the lens refracts it).
const GLASS_GROW_X: f32 = 5.0;
const GLASS_GROW_Y: f32 = 5.2;
/// Extra horizontal stretch proportional to slide speed.
const VELOCITY_STRETCH_MAX: f32 = 2.4;

/// Spring parameters tuned to Apple's fluid switch feel (~260ms, subtle bounce).
const SPRING_K: f32 = 420.0;
const SPRING_C: f32 = 28.0;
/// Rate at which the glass morph factor approaches its target (per second).
const GLASS_RATE: f32 = 18.0;

#[derive(Clone, Copy, Debug)]
struct SwitchAnim {
    pos: f32,
    vel: f32,
    glass: f32,
    last_on: bool,
    dragging: bool,
    drag_moved: bool,
    press_x: f32,
}

impl SwitchAnim {
    fn new(on: bool) -> Self {
        Self {
            pos: if on { 1.0 } else { 0.0 },
            vel: 0.0,
            glass: 0.0,
            last_on: on,
            dragging: false,
            drag_moved: false,
            press_x: 0.0,
        }
    }

    /// Advance the damped harmonic spring by `dt` seconds toward `target`.
    fn step_spring(&mut self, target: f32, dt: f32) {
        // Semi-implicit Euler in small substeps keeps the spring rock-solid
        // even on 30 fps frames.
        let steps = 2;
        let h = dt / steps as f32;
        for _ in 0..steps {
            let accel = SPRING_K * (target - self.pos) - SPRING_C * self.vel;
            self.vel += accel * h;
            self.pos += self.vel * h;
        }
        // Clamp extreme numerical overshoot while preserving the soft bounce.
        self.pos = self.pos.clamp(-0.08, 1.08);
        if (target - self.pos).abs() < 0.0015 && self.vel.abs() < 0.005 {
            self.pos = target;
            self.vel = 0.0;
        }
    }
}

/// Interactive Apple Liquid Glass switch: supports both click-to-toggle (with
/// spring bounce + mid-flight glass droplet morph) and press-and-drag across
/// the track.
pub(super) fn show(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let (rect, mut resp) = ui.allocate_exact_size(SWITCH_SIZE, egui::Sense::click_and_drag());
    let id = resp.id.with("apple_liquid_glass_switch");
    let mut anim = ui.ctx().data_mut(|d| d.get_temp::<SwitchAnim>(id)).unwrap_or_else(|| SwitchAnim::new(*on));

    // External state change (e.g. another toggle flipped this one): let the
    // spring animate cleanly to the new target.
    if anim.last_on != *on && !anim.dragging {
        anim.last_on = *on;
    }

    let dt = ui.input(|i| i.stable_dt).clamp(1.0 / 240.0, 1.0 / 30.0);
    let pointer_pos = ui.input(|i| i.pointer.interact_pos());

    if resp.drag_started() {
        anim.dragging = true;
        anim.drag_moved = false;
        anim.press_x = pointer_pos.map_or(rect.center().x, |p| p.x);
    }

    if anim.dragging && resp.dragged()
        && let Some(p) = pointer_pos
    {
        if (p.x - anim.press_x).abs() > 3.0 {
            anim.drag_moved = true;
        }
        if anim.drag_moved {
            let travel_min = rect.left() + TRACK_INSET + KNOB_REST.x * 0.5;
            let travel_max = rect.right() - TRACK_INSET - KNOB_REST.x * 0.5;
            let raw = (p.x - travel_min) / (travel_max - travel_min).max(1.0);
            // Soft rubber-band resistance past the track ends.
            let rubber = if raw < 0.0 {
                raw * 0.12
            } else if raw > 1.0 {
                1.0 + (raw - 1.0) * 0.12
            } else {
                raw
            };
            let prev = anim.pos;
            anim.pos = rubber.clamp(-0.06, 1.06);
            anim.vel = ((anim.pos - prev) / dt).clamp(-12.0, 12.0);
        }
    }

    if resp.drag_stopped() {
        if anim.drag_moved {
            let next = anim.pos >= 0.5;
            if next != *on {
                *on = next;
                resp.mark_changed();
            }
        } else {
            // Short press-release without dragging behaves like a tap.
            *on = !*on;
            resp.mark_changed();
        }
        anim.last_on = *on;
        anim.dragging = false;
        anim.drag_moved = false;
    } else if resp.clicked() {
        *on = !*on;
        anim.last_on = *on;
        resp.mark_changed();
    }

    let target = if *on { 1.0 } else { 0.0 };
    if !(anim.dragging && anim.drag_moved) {
        anim.step_spring(target, dt);
    }

    // Apple Liquid Glass material behavior:
    // - Press/drag immediately blooms the knob into a clear magnifying lens.
    // - Mid-flight velocity pulses the lens open as it glides across the track.
    // - Hover adds a quiet desktop lift & specular hint (~0.18).
    let pressed = resp.is_pointer_button_down_on() || anim.dragging;
    let flight = (anim.vel.abs() / 5.5).clamp(0.0, 1.0).max(((target - anim.pos).abs() * 2.2).clamp(0.0, 1.0));
    let glass_target = if pressed {
        1.0
    } else if flight > 0.12 {
        (flight * 0.92).min(0.95)
    } else if resp.hovered() {
        0.18
    } else {
        0.0
    };
    let alpha = 1.0 - (-GLASS_RATE * dt).exp();
    anim.glass += (glass_target - anim.glass) * alpha;
    if (glass_target - anim.glass).abs() < 0.002 {
        anim.glass = glass_target;
    }

    let settling = anim.vel.abs() > 0.005
        || (target - anim.pos).abs() > 0.0015
        || (glass_target - anim.glass).abs() > 0.002
        || anim.dragging;
    if settling {
        ui.ctx().request_repaint();
    }

    ui.ctx().data_mut(|d| d.insert_temp(id, anim));

    if ui.is_rect_visible(rect) {
        let stretch = (anim.vel.abs() / 8.5).clamp(0.0, 1.0);
        paint(ui.painter(), rect, anim.pos, anim.glass, stretch);
    }

    let cursor = if anim.dragging {
        egui::CursorIcon::Grabbing
    } else {
        egui::CursorIcon::PointingHand
    };
    resp.on_hover_cursor(cursor)
}

/// Draw the switch in `rect` (`40 × 22`):
/// - `pos`: slide progress (`0.0` = off .. `1.0` = on, may softly overshoot)
/// - `glass`: `0.0` = quiet white capsule at rest .. `1.0` = clear magnifying Liquid Glass droplet
/// - `stretch`: `0.0..=1.0` extra horizontal elongation while in motion
pub(super) fn paint(p: &egui::Painter, rect: Rect, pos: f32, glass: f32, stretch: f32) {
    let t = pos.clamp(0.0, 1.0);
    track(p, track_rect(rect), t, glass);
    knob(p, knob_rect(rect, pos, glass, stretch), t, glass);
}

/// The capsule track fills the `40 × 22` switch rect cleanly.
fn track_rect(rect: Rect) -> Rect {
    rect
}

/// The Apple elongated capsule thumb at `pos`, expanding into a magnifying
/// Liquid Glass droplet as `glass` rises and stretching subtly with velocity.
fn knob_rect(rect: Rect, pos: f32, glass: f32, stretch: f32) -> Rect {
    let w = KNOB_REST.x + GLASS_GROW_X * glass + VELOCITY_STRETCH_MAX * stretch;
    let h = KNOB_REST.y + GLASS_GROW_Y * glass;
    let min_x = rect.left() + TRACK_INSET + KNOB_REST.x * 0.5;
    let max_x = rect.right() - TRACK_INSET - KNOB_REST.x * 0.5;
    // Allow subtle elastic spring overshoot while keeping the droplet anchored
    // visually to the track.
    let x = min_x + (max_x - min_x) * pos;
    Rect::from_center_size(pos2(x, rect.center().y), vec2(w, h))
}

fn track(p: &egui::Painter, rect: Rect, t: f32, glass: f32) {
    let light = is_light();
    let r = rect.height() / 2.0;

    // Soft Apple blue bloom behind the active track (tight so it never looks muddy).
    if t > 0.01 {
        let glow_col = if light { APPLE_BLUE_LIGHT } else { APPLE_BLUE_DARK };
        let boost = 0.24 + 0.10 * glass;
        blur(p, rect, glow_col.gamma_multiply(boost * t), 4.5);
    }

    // Off state: translucent Apple neutral well (kept away from Liquid Glass
    // panel markers so the track itself isn't hijacked by glassify).
    let off = if light {
        Color32::from_rgba_unmultiplied(120, 120, 128, 60)
    } else {
        Color32::from_rgba_unmultiplied(118, 118, 128, 92)
    };
    p.rect_filled(rect, r, off);

    // Subtle recessed top inner shadow when off.
    let shade = if light { 28.0 } else { 78.0 } * (1.0 - t);
    if shade > 1.0 {
        half_rim(p, rect, true, Color32::from_black_alpha(shade as u8), 1.5);
    }

    // On state: crisp Apple system blue with a gentle horizontal sheen.
    if t > 0.01 {
        let (left_c, right_c) = if light {
            (APPLE_BLUE_LIGHT, APPLE_BLUE_LIGHT_HI)
        } else {
            (APPLE_BLUE_DARK, APPLE_BLUE_DARK_HI)
        };
        gradient(p, rect, left_c.gamma_multiply(t), right_c.gamma_multiply(t));
        half_rim(p, rect, true, Color32::from_white_alpha((64.0 * t) as u8), 1.0);
    }

    // Crisp outer hairline so the refractive droplet has a high-contrast rim to
    // bend when it passes over the edge.
    let off_edge = if light { Color32::from_black_alpha(26) } else { Color32::from_white_alpha(38) };
    let on_edge = Color32::from_rgba_unmultiplied(190, 222, 255, 125);
    p.rect_stroke(rect, r, Stroke::new(1.0_f32, mix(off_edge, on_edge, t)), StrokeKind::Inside);
}

fn knob(p: &egui::Painter, rect: Rect, t: f32, glass: f32) {
    let light = is_light();
    let r = rect.height() / 2.0;

    if crate::liquid_glass::active() {
        let frost = knob_frost(t, glass);
        let style = crate::liquid_glass::Style {
            // Clearer lens as `glass` rises so the track edge magnifies sharply.
            blur: 1.0 - 0.65 * glass,
            bezel: 4.0 + 3.2 * glass,
            refract: 1.8 + 5.7 * glass,
            tint: [1.0, 1.0, 1.0, frost],
            vibrancy: 0.15 + 0.30 * glass,
            spec: 0.65 + 0.90 * glass,
            shadow: [
                0.0,
                1.5 + 1.8 * glass,
                4.5 + 4.5 * glass,
                if light { 0.24 + 0.10 * glass } else { 0.38 + 0.16 * glass },
            ],
        };
        let cb = crate::liquid_glass::callback(rect, CornerRadius::from(r), style, p.opacity());
        p.add(egui::Shape::Callback(cb));
        // Extra crisp specular highlight on the upper glass rim during touch/flight.
        if glass > 0.05 {
            half_rim(p, rect, true, Color32::from_white_alpha((160.0 * glass) as u8), 1.1);
            half_rim(p, rect, false, Color32::from_white_alpha((65.0 * glass) as u8), 0.9);
        }
    } else {
        // Software / non-shader fallback: still delivers the Apple Liquid Glass
        // morph (opaque white capsule -> clear specular glass droplet).
        let shadow_y = 1.5 + 1.6 * glass;
        let shadow_blur = 4.5 + 3.5 * glass;
        let shadow_a = if light { (58.0 + 24.0 * glass) as u8 } else { (100.0 + 35.0 * glass) as u8 };
        blur(p, rect.translate(vec2(0.0, shadow_y)), Color32::from_black_alpha(shadow_a), shadow_blur);

        let fill_a = (knob_frost(t, glass) * 255.0).round() as u8;
        p.rect_filled(rect, r, Color32::from_rgba_unmultiplied(255, 255, 255, fill_a));

        // Top specular crescent + faint lower caustic bounce when glass is active.
        let rim_a = (70.0 + 165.0 * glass).min(245.0) as u8;
        half_rim(p, rect, true, Color32::from_white_alpha(rim_a), 1.25);
        if glass > 0.05 {
            half_rim(p, rect, false, Color32::from_white_alpha((110.0 * glass) as u8), 1.0);
            p.rect_stroke(
                rect,
                r,
                Stroke::new(1.0_f32, Color32::from_white_alpha((130.0 * glass) as u8)),
                StrokeKind::Inside,
            );
        }
    }
}

/// Opacity of the white fill inside the capsule: quiet opaque white at rest
/// (`~0.96`), turning into a crystal-clear magnifying lens (`~0.14`) during
/// touch, drag, or slide flight.
fn knob_frost(t: f32, glass: f32) -> f32 {
    let rest = 0.96 - 0.02 * t;
    let clear = 0.14 + 0.04 * (1.0 - t);
    (rest + (clear - rest) * glass).clamp(0.12, 0.98)
}

fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    Color32::from(egui::Rgba::from(a) * (1.0 - t) + egui::Rgba::from(b) * t)
}

/// A soft blurred capsule (ambient glow and drop shadow).
fn blur(p: &egui::Painter, rect: Rect, color: Color32, width: f32) {
    p.add(RectShape::filled(rect, CornerRadius::from(rect.height() / 2.0), color).with_blur_width(width));
}

/// The upper (`top`) or lower half of the capsule's rim only.
fn half_rim(p: &egui::Painter, rect: Rect, top: bool, color: Color32, width: f32) {
    let half = if top {
        Rect::from_min_max(rect.min - vec2(1.0, 1.0), pos2(rect.right() + 1.0, rect.center().y))
    } else {
        Rect::from_min_max(pos2(rect.left() - 1.0, rect.center().y), rect.max + vec2(1.0, 1.0))
    };
    p.with_clip_rect(half.intersect(p.clip_rect())).rect_stroke(
        rect,
        rect.height() / 2.0,
        Stroke::new(width, color),
        StrokeKind::Inside,
    );
}

/// The capsule filled left to right from `left` to `right`.
fn gradient(p: &egui::Painter, rect: Rect, left: Color32, right: Color32) {
    let r = rect.height() / 2.0;
    let c = rect.center();
    let at = |x: f32| mix(left, right, ((x - rect.left()) / rect.width()).clamp(0.0, 1.0));
    let n = 18;
    let mut edge: Vec<Pos2> = Vec::with_capacity(2 * (n + 1));
    for i in 0..=n {
        let a = -FRAC_PI_2 + PI * i as f32 / n as f32;
        edge.push(pos2(rect.right() - r + r * a.cos(), c.y + r * a.sin()));
    }
    for i in 0..=n {
        let a = FRAC_PI_2 + PI * i as f32 / n as f32;
        edge.push(pos2(rect.left() + r + r * a.cos(), c.y + r * a.sin()));
    }
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(c, at(c.x));
    for q in &edge {
        mesh.colored_vertex(*q, at(q.x));
    }
    let m = edge.len() as u32;
    for i in 0..m {
        mesh.add_triangle(0, 1 + i, 1 + (i + 1) % m);
    }
    p.add(egui::Shape::mesh(mesh));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn switch() -> Rect {
        Rect::from_min_size(pos2(100.0, 50.0), SWITCH_SIZE)
    }

    #[test]
    fn resting_capsule_is_inset_inside_the_track() {
        let (s, track) = (switch(), track_rect(switch()));
        assert_eq!(track, s);
        let left_knob = knob_rect(s, 0.0, 0.0, 0.0);
        let right_knob = knob_rect(s, 1.0, 0.0, 0.0);
        assert!(s.contains_rect(left_knob));
        assert!(s.contains_rect(right_knob));
        assert_eq!(left_knob.left(), s.left() + TRACK_INSET);
        assert_eq!(right_knob.right(), s.right() - TRACK_INSET);
        assert!(left_knob.width() > left_knob.height(), "Apple pill knob is elongated");
    }

    #[test]
    fn active_glass_droplet_grows_to_straddle_the_track_rim() {
        let s = switch();
        let rest = knob_rect(s, 0.5, 0.0, 0.0);
        let active = knob_rect(s, 0.5, 1.0, 0.5);
        assert!(active.width() > rest.width());
        assert!(active.height() > s.height(), "active droplet magnifies past the track edge");
    }

    #[test]
    fn the_knob_is_opaque_at_rest_and_clear_glass_when_active() {
        assert!(knob_frost(0.0, 0.0) > 0.92);
        assert!(knob_frost(1.0, 0.0) > 0.90);
        assert!(knob_frost(1.0, 1.0) < 0.20);
        assert!(knob_frost(1.0, 1.0) >= 0.12);
    }

    #[test]
    fn spring_overshoots_softly_and_settles_on_target() {
        let mut anim = SwitchAnim::new(false);
        let mut peak = 0.0_f32;
        for _ in 0..90 {
            anim.step_spring(1.0, 1.0 / 60.0);
            peak = peak.max(anim.pos);
        }
        assert!(peak > 1.0, "expected a gentle Apple spring overshoot, got peak={peak}");
        assert!(peak <= 1.08, "overshoot should stay subtle, got peak={peak}");
        assert!((anim.pos - 1.0).abs() < 0.002, "expected spring to settle, got {}", anim.pos);
        assert!(anim.vel.abs() < 0.01);
    }
}
