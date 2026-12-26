//! The memory map & memory explorer: the AI's long-term memories
//! (`src/memory.rs`) as both an interactive 3D brain and a clean searchable
//! list.
//!
//! Each bright point in the 3D brain is one memory; points of one colour share
//! a topic and gather in one region of the brain, linked to their nearest
//! neighbours. Users can browse, search (by title, details, or topic), sort
//! (Newest / Oldest / A–Z), and solo-filter by topic directly from the list in
//! either **Brain** mode (3D brain + live list/reader side-by-side, with smooth
//! auto-focus rotation) or **List** mode (full-width 2-pane library).
//!
//! Opened from AI Settings → Memory (`src/ai_settings.rs`), or → Role play for
//! role play's own memories (the same explorer, a separate store).

use std::f32::consts::{PI, TAU};

use eframe::egui;
use egui::{Color32, CornerRadius, Pos2, Rect, Stroke, Vec2};

use crate::memory::{format_date, MemoryKind, MemoryStore};
use crate::theme::*;

/// Topic colours, in topic order (wraps after ten).
const TOPIC_COLORS: [Color32; 10] = [
    Color32::from_rgb(212, 83, 126),  // pink
    Color32::from_rgb(127, 119, 221), // purple
    Color32::from_rgb(29, 158, 117),  // teal
    Color32::from_rgb(214, 140, 40),  // amber
    Color32::from_rgb(55, 138, 221),  // blue
    Color32::from_rgb(226, 75, 74),   // red
    Color32::from_rgb(59, 179, 195),  // cyan
    Color32::from_rgb(139, 195, 74),  // green
    Color32::from_rgb(242, 169, 59),  // orange
    Color32::from_rgb(178, 106, 217), // violet
];

/// The colour of topic `i` (also used by the settings tab's topic list).
pub fn topic_color(i: usize) -> Color32 {
    TOPIC_COLORS[i % TOPIC_COLORS.len()]
}

/// The haze and neuron colour: the mockup's soft purple.
const HAZE: Color32 = Color32::from_rgb(127, 119, 221);

/// The brain volume as ellipsoids (centre, radii) in brain space: x runs
/// left → right, y down → up, z back → front.
const PARTS: [([f32; 3], [f32; 3]); 6] = [
    ([-0.30, 0.10, 0.00], [0.40, 0.52, 0.92]),  // left hemisphere
    ([0.30, 0.10, 0.00], [0.40, 0.52, 0.92]),   // right hemisphere
    ([-0.40, -0.22, 0.18], [0.22, 0.24, 0.48]), // left temporal lobe
    ([0.40, -0.22, 0.18], [0.22, 0.24, 0.48]),  // right temporal lobe
    ([0.00, -0.36, -0.66], [0.46, 0.22, 0.30]), // cerebellum
    ([0.00, -0.62, -0.30], [0.11, 0.30, 0.12]), // brainstem
];

/// Where each topic's memories gather, in topic order: the frontal, parietal,
/// temporal and occipital lobes on each side, the cerebellum, then the core.
const ANCHORS: [[f32; 3]; 10] = [
    [-0.28, 0.28, 0.55],  // left frontal
    [0.28, 0.28, 0.55],   // right frontal
    [-0.30, 0.42, -0.15], // left parietal
    [0.30, 0.42, -0.15],  // right parietal
    [-0.42, -0.20, 0.22], // left temporal
    [0.42, -0.20, 0.22],  // right temporal
    [-0.28, 0.10, -0.68], // left occipital
    [0.28, 0.10, -0.68],  // right occipital
    [0.00, -0.36, -0.66], // cerebellum
    [0.00, -0.15, 0.05],  // core
];

/// The view's starting angle: a three-quarter side view, front to the right,
/// looking slightly down.
const START_YAW: f32 = -1.30;
const START_PITCH: f32 = 0.24;

/// A tiny deterministic RNG (xorshift64*), so the cloud and every memory's
/// position come out the same on every run.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng((seed ^ 0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
}

/// How deep `p` sits in the brain: `None` outside, else the smallest
/// normalised ellipsoid distance (0 at a part's centre, 1 at its surface).
fn depth_in_brain(p: [f32; 3]) -> Option<f32> {
    // The longitudinal fissure between the hemispheres, open at the top.
    if p[0].abs() < 0.035 && p[1] > -0.05 {
        return None;
    }
    let mut best: Option<f32> = None;
    for (c, r) in PARTS {
        let q = ((p[0] - c[0]) / r[0]).powi(2) + ((p[1] - c[1]) / r[1]).powi(2) + ((p[2] - c[2]) / r[2]).powi(2);
        if q <= 1.0 {
            best = Some(best.map_or(q, |b: f32| b.min(q)));
        }
    }
    best
}

/// Share of the points each part gets, in `PARTS` order. Sampling by volume
/// alone would leave the small parts (cerebellum, brainstem) nearly empty,
/// and they're what make the cloud read as a brain rather than an oval.
const PART_SHARE: [f32; 6] = [0.31, 0.31, 0.08, 0.08, 0.15, 0.07];

/// About `n` points in the brain with the part each came from, favouring the
/// outer surface by `bias` (0 = uniform through the volume; higher = more of
/// a shell, which shows the shape).
fn sample_brain(rng: &mut Rng, n: usize, bias: f32) -> Vec<([f32; 3], usize)> {
    let mut out = Vec::with_capacity(n);
    for (k, &(c, r)) in PARTS.iter().enumerate() {
        let want = (n as f32 * PART_SHARE[k]).round() as usize;
        let (mut got, mut tries) = (0, 0);
        while got < want && tries < want * 400 + 1000 {
            tries += 1;
            let p = [
                c[0] + r[0] * rng.range(-1.0, 1.0),
                c[1] + r[1] * rng.range(-1.0, 1.0),
                c[2] + r[2] * rng.range(-1.0, 1.0),
            ];
            let own = ((p[0] - c[0]) / r[0]).powi(2) + ((p[1] - c[1]) / r[1]).powi(2) + ((p[2] - c[2]) / r[2]).powi(2);
            if own > 1.0 {
                continue;
            }
            // Depth in the whole brain, so points buried where parts
            // overlap stay rare and the outer surface carries the shape.
            let Some(q) = depth_in_brain(p) else { continue };
            if rng.f() < (1.0 - bias) + bias * q * q {
                out.push((p, k));
                got += 1;
            }
        }
    }
    out
}

fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// Each point linked to its `k` nearest neighbours (pairs listed once).
fn nearest_links(points: &[[f32; 3]], k: usize) -> Vec<(usize, usize)> {
    let mut links = Vec::new();
    for i in 0..points.len() {
        let mut near: Vec<(f32, usize)> =
            (0..points.len()).filter(|&j| j != i).map(|j| (dist2(points[i], points[j]), j)).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, j) in near.iter().take(k) {
            let pair = (i.min(j), i.max(j));
            if !links.contains(&pair) {
                links.push(pair);
            }
        }
    }
    links
}

/// The fixed backdrop: soft haze, faint neurons and their wiring.
struct Cloud {
    /// Position, radius (brain units) and opacity.
    haze: Vec<([f32; 3], f32, f32)>,
    /// Position and radius (screen points).
    dots: Vec<([f32; 3], f32)>,
    links: Vec<(usize, usize)>,
}

fn build_cloud() -> Cloud {
    let mut rng = Rng::new(7);
    // Haze puffs shrink with the part they sit in, so the small parts keep
    // a crisp outline instead of dissolving into one blob.
    const PUFF: [f32; 6] = [1.0, 1.0, 0.75, 0.75, 0.7, 0.5];
    let haze = sample_brain(&mut rng, 420, 0.8)
        .into_iter()
        .map(|(p, k)| {
            let r = rng.range(0.045, 0.095) * PUFF[k];
            let a = rng.range(0.035, 0.075);
            (p, r, a)
        })
        .collect();
    let dot_pts: Vec<[f32; 3]> = sample_brain(&mut rng, 300, 0.9).into_iter().map(|(p, _)| p).collect();
    let links = nearest_links(&dot_pts, 2);
    let dots = dot_pts.into_iter().map(|p| (p, rng.range(1.0, 2.0))).collect();
    Cloud { haze, dots, links }
}

/// One memory's place in the brain.
struct Node {
    topic: usize,
    id: u64,
    pos: [f32; 3],
}

/// Where every memory sits, rebuilt when the store changes.
struct Layout {
    revision: u64,
    nodes: Vec<Node>,
    links: Vec<(usize, usize)>,
}

fn build_layout(store: &MemoryStore) -> Layout {
    let mut nodes: Vec<Node> = Vec::new();
    let mut links = Vec::new();
    for (ti, topic) in store.topics.iter().enumerate() {
        let mut anchor = ANCHORS[ti % ANCHORS.len()];
        // Topics past the tenth reuse a region, shifted so they don't overlap.
        let wrap = (ti / ANCHORS.len()) as f32;
        anchor[1] += 0.12 * wrap * if ti % 2 == 0 { 1.0 } else { -1.0 };
        let radius = 0.10 + 0.025 * (topic.memories.len() as f32).sqrt().min(8.0);
        let first = nodes.len();
        for m in &topic.memories {
            // Seeded by the memory's id: a memory keeps its spot across runs.
            let mut rng = Rng::new(m.id.wrapping_mul(0x9E37_79B9) ^ ((ti as u64) << 40));
            let mut pos = anchor;
            for attempt in 0..120 {
                let v = loop {
                    let v = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
                    if v[0] * v[0] + v[1] * v[1] + v[2] * v[2] <= 1.0 {
                        break v;
                    }
                };
                let cand = [anchor[0] + v[0] * radius, anchor[1] + v[1] * radius, anchor[2] + v[2] * radius];
                if depth_in_brain(cand).is_none() {
                    continue;
                }
                let crowded = nodes[first..].iter().any(|n| dist2(n.pos, cand) < 0.05 * 0.05);
                if crowded && attempt < 100 {
                    continue;
                }
                pos = cand;
                break;
            }
            nodes.push(Node { topic: ti, id: m.id, pos });
        }
        let pts: Vec<[f32; 3]> = nodes[first..].iter().map(|n| n.pos).collect();
        links.extend(nearest_links(&pts, 2).into_iter().map(|(a, b)| (first + a, first + b)));
    }
    Layout { revision: store.revision, nodes, links }
}

/// Rotation + perspective for one frame.
struct View {
    cy: f32,
    sy: f32,
    cp: f32,
    sp: f32,
    unit: f32,
    center: Pos2,
}

impl View {
    fn new(yaw: f32, pitch: f32, rect: Rect, zoom: f32) -> Self {
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let unit = rect.width().min(rect.height() * 1.45) * 0.36 * zoom;
        // The brain spans y = -0.94 … 0.64; lift it a little so that span sits
        // centred once the downward tilt (pitch) is applied.
        let center = rect.center() - egui::vec2(0.0, 0.08 * unit);
        View { cy, sy, cp, sp, unit, center }
    }

    /// Screen position, perspective scale and nearness (0 far … 1 near).
    fn project(&self, p: [f32; 3]) -> (Pos2, f32, f32) {
        let x1 = p[0] * self.cy - p[2] * self.sy;
        let z1 = p[0] * self.sy + p[2] * self.cy;
        let y2 = p[1] * self.cp - z1 * self.sp;
        let z2 = p[1] * self.sp + z1 * self.cp;
        let s = 3.4 / (3.4 - z2);
        let pos = self.center + egui::vec2(x1 * s * self.unit, -y2 * s * self.unit);
        (pos, s, ((z2 + 1.0) * 0.5).clamp(0.0, 1.0))
    }
}

/// Yaw and pitch angles that rotate a 3D brain point `p` straight toward the
/// front of the camera so the user doesn't have to hunt for it.
fn focus_angles(p: [f32; 3]) -> (f32, f32) {
    let yaw = p[0].atan2(p[2]);
    let r_xz = (p[0] * p[0] + p[2] * p[2]).sqrt();
    let pitch = p[1].atan2(r_xz.max(0.25)).clamp(-0.65, 0.65);
    (yaw, pitch)
}

/// Shortest signed angular difference from `a` to `b`, wrapped to `(-PI, PI]`.
fn angle_diff(a: f32, b: f32) -> f32 {
    let mut d = (b - a + PI).rem_euclid(TAU) - PI;
    if d <= -PI {
        d += TAU;
    }
    d
}

/// A radial glow: `col` at the centre, half strength at 45% of the radius,
/// fully clear at the rim, so there are no hard ring edges.
fn soft_glow(painter: &egui::Painter, c: Pos2, r: f32, col: Color32) {
    let n = 40u32;
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(c, col);
    let mid = col.gamma_multiply(0.5);
    for i in 0..n {
        let a = i as f32 / n as f32 * TAU;
        let d = egui::vec2(a.cos(), a.sin());
        mesh.colored_vertex(c + d * (r * 0.45), mid);
        mesh.colored_vertex(c + d * r, Color32::TRANSPARENT);
    }
    for i in 0..n {
        let (m0, o0) = (1 + 2 * i, 2 + 2 * i);
        let (m1, o1) = (1 + 2 * ((i + 1) % n), 2 + 2 * ((i + 1) % n));
        mesh.add_triangle(0, m0, m1);
        mesh.add_triangle(m0, o0, o1);
        mesh.add_triangle(m0, o1, m1);
    }
    painter.add(mesh);
}

/// How the explorer lays out the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ViewMode {
    /// Clean 2-pane library: searchable memory list on the left, reader on the right.
    List,
    /// Interactive 3D brain on the left, live list / reader on the right.
    #[default]
    Brain,
}

/// Order of memories in the browsable list.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum SortOrder {
    #[default]
    Newest,
    Oldest,
    Alpha,
}

/// What the detail pane shows.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Panel {
    /// Nothing selected: browsable list in Brain mode, calm prompt in List mode.
    #[default]
    Overview,
    /// The selected memory.
    View,
    Edit,
    ConfirmDelete,
    /// Writing a new memory by hand.
    New,
}

/// One matching memory entry for list rendering and prev/next navigation.
#[derive(Clone, Copy)]
struct Entry {
    topic_idx: usize,
    mem_idx: usize,
    id: u64,
    stamp: i64,
}

/// The memory map window's state, owned by `LlmState`.
pub struct MapState {
    pub open: bool,
    /// The back button was clicked: the window closes and AI Settings (where
    /// the map is opened from) comes back.
    back: bool,
    /// Which store the map shows: the main memory or role play's.
    kind: MemoryKind,
    /// List library vs 3D brain view.
    mode: ViewMode,
    /// Sort order for the browsable memory list.
    sort: SortOrder,
    /// Role play: the character's name, for the title ("Mira's memories").
    ai_name: String,
    /// A memory just forgotten, for the window to finish off (role play
    /// deletes the album picture it was about).
    forgotten: Option<crate::memory::Memory>,
    /// Rotation the user dragged to (the idle sway swings around it).
    base_yaw: f32,
    pitch: f32,
    zoom: f32,
    /// Smooth camera focus target `(yaw, pitch)` when a memory is picked from
    /// the list so its dot swings cleanly to the front.
    focus_target: Option<(f32, f32)>,
    /// Idle-sway clock (seconds); frozen while the pointer is over the brain
    /// or while focused on a memory so points hold still to be clicked.
    sway: f64,
    last_time: Option<f64>,
    search: String,
    /// Solo topic filter (`None` = All topics).
    active_topic: Option<String>,
    /// The selected memory's id (ids are unique across topics).
    selected: Option<u64>,
    /// Memory currently hovered in the list (highlighted live in the 3D brain).
    list_hovered: Option<u64>,
    panel: Panel,
    draft_topic: String,
    draft_new_topic: String,
    draft_title: String,
    draft_text: String,
    cloud: Option<Cloud>,
    layout: Option<Layout>,
    /// The album pictures the memories are about, by name (`Memory::image`),
    /// once decoded: shown in the list's rows and in the reader.
    thumbs: std::collections::HashMap<String, egui::TextureHandle>,
}

impl Default for MapState {
    fn default() -> Self {
        Self {
            open: false,
            back: false,
            kind: MemoryKind::Main,
            mode: ViewMode::Brain,
            sort: SortOrder::Newest,
            ai_name: String::new(),
            forgotten: None,
            base_yaw: START_YAW,
            pitch: START_PITCH,
            zoom: 1.0,
            focus_target: None,
            sway: 0.0,
            last_time: None,
            search: String::new(),
            active_topic: None,
            selected: None,
            list_hovered: None,
            panel: Panel::Overview,
            draft_topic: String::new(),
            draft_new_topic: String::new(),
            draft_title: String::new(),
            draft_text: String::new(),
            cloud: None,
            layout: None,
            thumbs: std::collections::HashMap::new(),
        }
    }
}

/// Where the selected memory lives: (topic index, memory index).
fn find(store: &MemoryStore, id: u64) -> Option<(usize, usize)> {
    store
        .topics
        .iter()
        .enumerate()
        .find_map(|(ti, t)| t.memories.iter().position(|m| m.id == id).map(|mi| (ti, mi)))
}

/// Draw the memory map window when it's open. "Ask about this" puts a
/// question into the chat's input box and closes the map. `top` is where
/// the chat view starts (under the top bar).
pub fn window(ctx: &egui::Context, llm: &mut crate::llm::LlmState, top: f32) {
    if !llm.memory_map.open {
        return;
    }
    let mut map = std::mem::take(&mut llm.memory_map);
    map.ai_name = llm.roleplay.ai_display().to_string();
    // The pictures memories are about, for the list and the reader. They
    // decode off the UI thread, so one shows up a moment after its row.
    let wanted: Vec<String> = {
        let store = match map.kind {
            MemoryKind::Main => &llm.memory,
            MemoryKind::Roleplay => &llm.rp_memory,
        };
        store
            .topics
            .iter()
            .flat_map(|t| &t.memories)
            .filter_map(|m| m.image.clone())
            .filter(|name| !map.thumbs.contains_key(name))
            .collect()
    };
    for name in wanted {
        if let Some(tex) = crate::album::load(map.kind, &name).and_then(|p| llm.media_thumb(ctx, &p)) {
            map.thumbs.insert(name, tex);
        }
    }
    let mut ask: Option<String> = None;
    let screen = ctx.content_rect();
    let room = map_room(screen, top, llm.input_rect.map(|(card, _)| card));
    // The frame's 18-point margins and 1-point edge, both sides.
    const FRAME: f32 = 2.0 * (18.0 + 1.0);
    let size = egui::vec2(
        (screen.width() - 100.0).clamp(680.0, 1020.0).min(room.width() - FRAME).max(0.0),
        (room.height() - FRAME).clamp(0.0, 660.0),
    );
    egui::Window::new("Memory map")
        .id(egui::Id::new("memory_map_window"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, room.center() - screen.center())
        .frame(crate::settings::fresh_window_frame())
        .fixed_size(size)
        .show(ctx, |ui| {
            crate::settings::begin_main_look();
            let store = match map.kind {
                MemoryKind::Main => &mut llm.memory,
                MemoryKind::Roleplay => &mut llm.rp_memory,
            };
            map.ui(ui, store, &mut ask);
            crate::settings::end_main_look();
        });
    // Forgetting a memory about a kept picture deletes the picture (from
    // that memory's own album).
    if let Some(m) = map.forgotten.take()
        && let Some(image) = m.image
    {
        crate::album::remove(map.kind, &image);
    }
    if let Some(q) = ask {
        add_question(&mut llm.draft, &q);
        map.open = false;
    }
    if std::mem::take(&mut map.back) {
        map.open = false;
        llm.gen_settings_open = true;
    }
    llm.memory_map = map;
}

/// Where the map window may go: under the top bar (the chat view's `top`)
/// and above the chat's input card, which floats over every window, with a
/// small gap at each edge. On a short screen (or at a large interface size)
/// the map shrinks to fit rather than run under them or off the screen.
fn map_room(screen: Rect, top: f32, card: Option<Rect>) -> Rect {
    const GAP: f32 = 10.0;
    let bottom = card.map_or(screen.bottom(), |c| c.top()).min(screen.bottom());
    let top = top.clamp(screen.top(), bottom);
    Rect::from_min_max(
        egui::pos2(screen.left() + GAP, top + GAP),
        egui::pos2(screen.right() - GAP, (bottom - GAP).max(top + GAP)),
    )
}

/// "Ask about this" puts its question in the chat box without throwing away
/// what's typed there: an empty draft becomes the question, anything else
/// gets it on a new line after it.
fn add_question(draft: &mut String, question: &str) {
    if draft.trim().is_empty() {
        *draft = question.to_string();
    } else {
        draft.truncate(draft.trim_end().len());
        draft.push('\n');
        draft.push_str(question);
    }
}

impl MapState {
    /// Open the map on `kind`'s memories (switching stores starts afresh:
    /// no selection, search or topic filter carried over). Role play opens
    /// directly in the friendly **List** view by default so memories are
    /// immediately readable and searchable, with the 3D **Brain** one click away.
    pub fn show(&mut self, kind: MemoryKind) {
        let default_mode = match kind {
            MemoryKind::Roleplay => ViewMode::List,
            MemoryKind::Main => ViewMode::Brain,
        };
        self.show_in(kind, default_mode);
    }

    /// Open `kind`'s memories in a specific [`ViewMode`] (`List` or `Brain`).
    pub fn show_in(&mut self, kind: MemoryKind, mode: ViewMode) {
        if self.kind != kind {
            *self = MapState { kind, mode, ..Default::default() };
        } else {
            self.mode = mode;
        }
        self.open = true;
    }

    /// The window's title: "Memory map", or the character's memories.
    fn title(&self) -> String {
        match self.kind {
            MemoryKind::Main => "Memory map".to_string(),
            MemoryKind::Roleplay if self.ai_name.is_empty() || self.ai_name == "the AI" => {
                "Role play memories".to_string()
            }
            MemoryKind::Roleplay => format!("{}'s memories", self.ai_name),
        }
    }

    /// Collect all memories matching the current topic filter & search query,
    /// sorted by `self.sort`.
    fn matching_entries(&self, store: &MemoryStore) -> Vec<Entry> {
        let mut out = Vec::new();
        for (ti, topic) in store.topics.iter().enumerate() {
            if let Some(active) = &self.active_topic
                && &topic.name != active
            {
                continue;
            }
            for (mi, m) in topic.memories.iter().enumerate() {
                if self.matches(&topic.name, &m.title, &m.text) {
                    out.push(Entry { topic_idx: ti, mem_idx: mi, id: m.id, stamp: m.updated.max(m.created) });
                }
            }
        }
        match self.sort {
            SortOrder::Newest => out.sort_by(|a, b| b.stamp.cmp(&a.stamp).then_with(|| b.id.cmp(&a.id))),
            SortOrder::Oldest => out.sort_by(|a, b| a.stamp.cmp(&b.stamp).then_with(|| a.id.cmp(&b.id))),
            SortOrder::Alpha => out.sort_by(|a, b| {
                let ta = store.topics[a.topic_idx].memories[a.mem_idx].title.to_lowercase();
                let tb = store.topics[b.topic_idx].memories[b.mem_idx].title.to_lowercase();
                ta.cmp(&tb).then_with(|| b.stamp.cmp(&a.stamp))
            }),
        }
        out
    }

    /// Select memory `id`, open its reader, and smoothly rotate the 3D brain
    /// so its dot comes straight to the front.
    fn select_memory(&mut self, id: u64) {
        self.selected = Some(id);
        self.panel = Panel::View;
        if let Some(pos) = self.layout.as_ref().and_then(|l| l.nodes.iter().find(|n| n.id == id).map(|n| n.pos)) {
            // Reset idle sway offset into base_yaw so focusing starts seamlessly.
            self.base_yaw += 0.5 * (self.sway * 0.35).sin() as f32;
            self.sway = 0.0;
            self.focus_target = Some(focus_angles(pos));
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, store: &mut MemoryStore, ask: &mut Option<String>) {
        // Same rounded inputs as the Settings window.
        let radius = CornerRadius::same(10);
        let v = ui.visuals_mut();
        v.widgets.noninteractive.corner_radius = radius;
        v.widgets.inactive.corner_radius = radius;
        v.widgets.hovered.corner_radius = radius;
        v.widgets.active.corner_radius = radius;
        v.widgets.open.corner_radius = radius;

        if self.cloud.is_none() {
            self.cloud = Some(build_cloud());
        }
        if self.layout.as_ref().map(|l| l.revision) != Some(store.revision) {
            self.layout = Some(build_layout(store));
            if self.selected.is_some_and(|id| find(store, id).is_none()) {
                self.selected = None;
                if matches!(self.panel, Panel::View | Panel::Edit | Panel::ConfirmDelete) {
                    self.panel = Panel::Overview;
                }
            }
        }
        // Drop a stale solo topic filter if that topic was emptied/deleted.
        if let Some(active) = &self.active_topic
            && !store.topics.iter().any(|t| &t.name == active)
        {
            self.active_topic = None;
        }

        let entries = self.matching_entries(store);

        // Keyboard shortcuts when not typing in a text field:
        // - Esc backs out of edit/delete/new first, then closes the window.
        // - Up/Down step cleanly through matching memories.
        let typing = ui.ctx().memory(|m| m.focused().is_some());
        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            match self.panel {
                Panel::Edit | Panel::ConfirmDelete => self.panel = Panel::View,
                Panel::New => self.panel = Panel::Overview,
                _ => self.open = false,
            }
        } else if !typing && matches!(self.panel, Panel::Overview | Panel::View) && !entries.is_empty() {
            let step = if ui.input(|i| i.key_pressed(egui::Key::ArrowDown)) {
                1
            } else if ui.input(|i| i.key_pressed(egui::Key::ArrowUp)) {
                -1
            } else {
                0
            };
            if step != 0 {
                let cur = self.selected.and_then(|id| entries.iter().position(|e| e.id == id));
                let next_idx = match cur {
                    Some(i) => (i as i32 + step).rem_euclid(entries.len() as i32) as usize,
                    None if step > 0 => 0,
                    None => entries.len() - 1,
                };
                self.select_memory(entries[next_idx].id);
            }
        }

        // In List mode with memories available and nothing open yet, auto-select
        // the newest matching memory so the right-hand reader is immediately useful.
        if self.mode == ViewMode::List && self.panel == Panel::Overview && self.selected.is_none()
            && let Some(first) = entries.first()
        {
            self.selected = Some(first.id);
            self.panel = Panel::View;
        }

        self.header(ui, store);
        ui.add_space(10.0);
        self.filters(ui, store, entries.len());
        ui.add_space(10.0);

        let avail = ui.available_size().max(Vec2::ZERO);
        match self.mode {
            ViewMode::Brain => {
                // 320 points (clamped on narrow windows) gives the live list and
                // reader comfortable breathing room beside the 3D brain.
                let detail_w = 320.0_f32.min(avail.x * 0.45);
                let prev_hover = self.list_hovered;
                self.list_hovered = None;
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 16.0;
                    self.canvas(ui, egui::vec2((avail.x - detail_w - 16.0).max(0.0), avail.y), store, prev_hover);
                    ui.vertical(|ui| {
                        ui.set_width(detail_w);
                        ui.set_max_width(detail_w);
                        ui.set_height(avail.y);
                        const SCROLL_GUTTER: f32 = 12.0;
                        let mut scroll_ui = crate::edge_scroll_ui(ui, SCROLL_GUTTER);
                        egui::ScrollArea::vertical()
                            .id_salt("memory_detail_brain")
                            .auto_shrink([false, false])
                            .show(&mut scroll_ui, |ui| {
                                ui.set_width(detail_w);
                                ui.set_max_width(detail_w);
                                self.detail(ui, store, &entries, ask);
                            });
                        crate::edge_scroll_done(ui, &scroll_ui, SCROLL_GUTTER);
                    });
                });
                if self.list_hovered != prev_hover {
                    ui.ctx().request_repaint();
                }
            }
            ViewMode::List => {
                let list_w = (avail.x * 0.44).clamp(240.0, 410.0);
                let detail_w = (avail.x - list_w - 16.0).max(0.0);
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 16.0;
                    // Left column: always-visible searchable & sortable list.
                    ui.vertical(|ui| {
                        ui.set_width(list_w);
                        ui.set_max_width(list_w);
                        ui.set_height(avail.y);
                        egui::Frame::new()
                            .fill(crate::settings::well_fill())
                            .stroke(Stroke::new(1.0_f32, crate::settings::hairline()))
                            .corner_radius(CornerRadius::same(14))
                            .inner_margin(egui::Margin::same(10))
                            .show(ui, |ui| {
                                ui.set_width((list_w - 22.0).max(0.0));
                                ui.set_height((avail.y - 22.0).max(0.0));
                                self.list_header(ui, store, entries.len());
                                ui.add_space(6.0);
                                egui::ScrollArea::vertical()
                                    .id_salt("memory_list_pane")
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        self.memory_list(ui, store, &entries, true);
                                    });
                            });
                    });
                    // Right column: spacious reader / editor.
                    ui.vertical(|ui| {
                        ui.set_width(detail_w);
                        ui.set_max_width(detail_w);
                        ui.set_height(avail.y);
                        const SCROLL_GUTTER: f32 = 12.0;
                        let mut scroll_ui = crate::edge_scroll_ui(ui, SCROLL_GUTTER);
                        egui::ScrollArea::vertical()
                            .id_salt("memory_detail_list")
                            .auto_shrink([false, false])
                            .show(&mut scroll_ui, |ui| {
                                ui.set_width(detail_w);
                                ui.set_max_width(detail_w);
                                self.detail(ui, store, &entries, ask);
                            });
                        crate::edge_scroll_done(ui, &scroll_ui, SCROLL_GUTTER);
                    });
                });
            }
        }
    }

    /// Icon + title + counts on the left; `List | Brain` switch, "New memory",
    /// and close on the right.
    fn header(&mut self, ui: &mut egui::Ui, store: &MemoryStore) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if crate::settings::close_button(ui, "Close (Esc)") {
                    self.open = false;
                }
                if !store.load_failed && crate::settings::button(ui, "+ New memory").on_hover_text("Write a memory yourself").clicked() {
                    self.start_new(store);
                }
                crate::settings::segmented(
                    ui,
                    "memory_view_mode",
                    &mut self.mode,
                    &[(ViewMode::List, "List"), (ViewMode::Brain, "3D Brain")],
                    74.0,
                );
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    if back_button(ui) {
                        self.back = true;
                    }
                    ui.add(
                        egui::Image::new(egui::include_image!("../icons/ai-brain.svg"))
                            .fit_to_exact_size(egui::vec2(22.0, 22.0))
                            .tint(TEXT()),
                    );
                    let (n, t) = (store.count(), store.topics.len());
                    let counts = egui::RichText::new(format!(
                        "{n} {} · {t} {}",
                        if n == 1 { "memory" } else { "memories" },
                        if t == 1 { "topic" } else { "topics" }
                    ))
                    .color(MUTED())
                    .size(12.5);
                    let counts_w = egui::WidgetText::from(counts.clone())
                        .into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::FontSelection::Default)
                        .size()
                        .x;
                    let spacing = ui.spacing().item_spacing.x;
                    let title_w = (ui.available_width() - counts_w - spacing).max(0.0);
                    ui.scope(|ui| {
                        ui.set_max_width(title_w);
                        ui.add(egui::Label::new(egui::RichText::new(self.title()).color(TEXT()).strong().size(17.0)).truncate());
                    });
                    ui.label(counts);
                });
            });
        });
    }

    fn start_new(&mut self, store: &MemoryStore) {
        self.panel = Panel::New;
        self.draft_topic = match (&self.active_topic, store.topics.first()) {
            (Some(active), _) => active.clone(),
            (None, Some(t)) => t.name.clone(),
            (None, None) if self.kind == MemoryKind::Roleplay => "Story".to_string(),
            (None, None) => String::new(),
        };
        self.draft_new_topic.clear();
        self.draft_title.clear();
        self.draft_text.clear();
    }

    /// Search box (with instant clear button) + intuitive solo topic pills
    /// (`All` + one pill per topic).
    fn filters(&mut self, ui: &mut egui::Ui, store: &MemoryStore, matched: usize) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
            crate::settings::pill_field(
                ui,
                236.0,
                crate::emoji::TextEdit::singleline(&mut self.search).hint_text("Search titles, details, or topics…"),
            );
            if !self.search.is_empty() && crate::settings::clear_button(ui, "Clear search").clicked() {
                self.search.clear();
            }
            if !self.search.trim().is_empty() || self.active_topic.is_some() {
                let badge = if matched == 1 { "1 match".to_string() } else { format!("{matched} matches") };
                let col = if matched == 0 { Color32::from_rgb(214, 140, 40) } else { ACCENT1() };
                crate::settings::status_pill(ui, &badge, col);
            }
            if !store.topics.is_empty() {
                ui.add_space(4.0);
                let all_on = self.active_topic.is_none();
                if pill(ui, ACCENT1(), "All", store.count(), all_on, "Show all topics").clicked() {
                    self.active_topic = None;
                }
                for (ti, topic) in store.topics.iter().enumerate() {
                    let on = self.active_topic.as_deref() == Some(topic.name.as_str());
                    let tip = if on {
                        "Click again to show all topics".to_string()
                    } else {
                        format!("Show only {}", topic.name)
                    };
                    if pill(ui, topic_color(ti), &topic.name, topic.memories.len(), on, &tip).clicked() {
                        self.active_topic = if on { None } else { Some(topic.name.clone()) };
                    }
                }
            }
        });
    }

    fn matches(&self, topic: &str, title: &str, text: &str) -> bool {
        let q = self.search.trim().to_lowercase();
        q.is_empty()
            || topic.to_lowercase().contains(&q)
            || title.to_lowercase().contains(&q)
            || text.to_lowercase().contains(&q)
    }

    fn topic_visible(&self, topic_name: &str) -> bool {
        self.active_topic.as_deref().is_none_or(|a| a == topic_name)
    }

    /// Sort bar at the top of the browsable memory list.
    fn list_header(&mut self, ui: &mut egui::Ui, store: &MemoryStore, matched: usize) {
        ui.horizontal(|ui| {
            let label = match &self.active_topic {
                Some(t) => format!("{} ({matched})", t.to_uppercase()),
                None if !self.search.trim().is_empty() => format!("MATCHES ({matched})"),
                None => format!("ALL MEMORIES ({})", store.count()),
            };
            caption(ui, &label);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                for (order, text) in [(SortOrder::Alpha, "A–Z"), (SortOrder::Oldest, "Oldest"), (SortOrder::Newest, "Newest")] {
                    let active = self.sort == order;
                    let col = if active { ACCENT1() } else { MUTED() };
                    let resp = ui
                        .add(
                            egui::Button::new(egui::RichText::new(text).color(col).size(11.5))
                                .frame(false),
                        )
                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                    if resp.clicked() {
                        self.sort = order;
                    }
                }
            });
        });
    }

    /// Scrollable clickable list of matching memories (used in both List mode
    /// and the Brain mode's right-hand overview).
    fn memory_list(&mut self, ui: &mut egui::Ui, store: &MemoryStore, entries: &[Entry], show_topic_chip: bool) {
        if store.count() == 0 {
            ui.add_space(16.0);
            ui.label(egui::RichText::new("No memories yet").color(TEXT()).font(crate::settings::bold(14.0)));
            ui.add_space(4.0);
            let how = match self.kind {
                MemoryKind::Main => {
                    "Turn on Remember across chats in AI Settings, or add one yourself with + New memory."
                }
                MemoryKind::Roleplay => {
                    "Memories are written automatically as your role play unfolds, or you can add one with + New memory."
                }
            };
            ui.label(egui::RichText::new(how).color(MUTED()).size(12.5));
            return;
        }
        if entries.is_empty() {
            ui.add_space(16.0);
            ui.label(egui::RichText::new("No matching memories").color(TEXT()).font(crate::settings::bold(13.5)));
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("Try a different search word or clear the active topic filter.")
                    .color(MUTED())
                    .size(12.0),
            );
            ui.add_space(8.0);
            if crate::settings::button(ui, "Clear filters").clicked() {
                self.search.clear();
                self.active_topic = None;
            }
            return;
        }

        ui.spacing_mut().item_spacing.y = 6.0;
        for &e in entries {
            let topic = &store.topics[e.topic_idx];
            let m = &topic.memories[e.mem_idx];
            let col = topic_color(e.topic_idx);
            let is_sel = self.selected == Some(e.id);
            let has_snippet = !m.text.trim().is_empty();
            // A memory about a kept picture shows it (an empty tile while it
            // decodes).
            let picture = m.image.as_ref().map(|name| self.thumbs.get(name).cloned());
            let row_h = if has_snippet || picture.is_some() { 56.0 } else { 38.0 };
            let avail_w = ui.available_width().max(40.0);
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(avail_w, row_h), egui::Sense::click());
            let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            if resp.hovered() {
                self.list_hovered = Some(e.id);
            }
            if resp.clicked() {
                self.select_memory(e.id);
            }
            if !ui.is_rect_visible(rect) {
                continue;
            }

            let date_str = format_date(e.stamp);
            let date_galley = ui.painter().layout_no_wrap(date_str, egui::FontId::proportional(11.0), MUTED());
            let date_w = date_galley.size().x;

            let title_x = rect.left() + if picture.is_some() { 74.0 } else { 26.0 };
            let mut right_used = date_w + 16.0;
            let topic_chip = if show_topic_chip && self.active_topic.is_none() {
                let topic_g = elided(ui, &topic.name, egui::FontId::proportional(10.5), col, 86.0);
                let tw = topic_g.size().x;
                let tx = rect.right() - right_used - tw - 8.0;
                if tx > rect.left() + 100.0 {
                    right_used += tw + 14.0;
                    Some((tx, topic_g))
                } else {
                    None
                }
            } else {
                None
            };

            let title_w = (rect.right() - right_used - title_x).max(24.0);
            let title_g = elided(ui, &m.title, crate::settings::bold(13.0), TEXT(), title_w);
            let snip_g = if has_snippet {
                let one_line: String = m.text.split_whitespace().collect::<Vec<_>>().join(" ");
                let snip_w = (rect.right() - 12.0 - title_x).max(24.0);
                Some(elided(ui, &one_line, egui::FontId::proportional(11.5), MUTED(), snip_w))
            } else {
                None
            };

            let p = ui.painter();
            let fill = if is_sel {
                col.gamma_multiply(0.16)
            } else if resp.hovered() {
                if is_light() { Color32::from_black_alpha(12) } else { Color32::from_white_alpha(14) }
            } else {
                Color32::TRANSPARENT
            };
            let stroke = if is_sel {
                Stroke::new(1.0_f32, col.gamma_multiply(0.65))
            } else if resp.hovered() {
                Stroke::new(1.0_f32, crate::settings::hairline())
            } else {
                Stroke::NONE
            };
            p.rect(rect, CornerRadius::same(11), fill, stroke, egui::StrokeKind::Inside);

            // Coloured topic dot on the left.
            let dot_c = egui::pos2(rect.left() + 14.0, rect.top() + 17.0);
            p.circle_filled(dot_c, 4.0, col);

            if let Some(tex) = &picture {
                let tile = Rect::from_min_size(egui::pos2(rect.left() + 26.0, rect.center().y - 20.0), egui::vec2(40.0, 40.0));
                picture_tile(ui, tile, tex.as_ref(), CornerRadius::same(8));
            }

            // Date right-aligned on line 1.
            p.galley(egui::pos2(rect.right() - 10.0 - date_w, rect.top() + 11.0), date_galley, MUTED());

            if let Some((tx, topic_g)) = topic_chip {
                p.galley(egui::pos2(tx, rect.top() + 11.5), topic_g, col);
            }

            // Bold title on line 1.
            p.galley(egui::pos2(title_x, rect.top() + 9.0), title_g, TEXT());

            // Single-line preview snippet on line 2.
            if let Some(snip_g) = snip_g {
                p.galley(egui::pos2(title_x, rect.top() + 31.0), snip_g, MUTED());
            }
        }
    }

    /// The 3D brain canvas.
    fn canvas(&mut self, ui: &mut egui::Ui, size: Vec2, store: &MemoryStore, list_hovered: Option<u64>) {
        let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        let light = is_light();
        let bg = if light { Color32::from_rgb(247, 247, 251) } else { Color32::from_rgb(16, 16, 20) };
        painter.rect_filled(rect, CornerRadius::same(14), bg);

        // --- Motion: smooth auto-focus, idle sway, drag to turn, scroll to zoom. ---
        let now = ui.input(|i| i.time);
        let dt = self.last_time.map_or(0.0, |t| (now - t).clamp(0.0, 0.1));
        self.last_time = Some(now);
        let hovering = resp.hovered() || resp.dragged() || list_hovered.is_some();

        if resp.dragged() {
            self.focus_target = None;
            let d = resp.drag_delta();
            self.base_yaw += d.x * 0.008;
            self.pitch = (self.pitch + d.y * 0.006).clamp(-0.9, 0.9);
        }
        if resp.hovered() {
            let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            self.zoom = (self.zoom * (1.0 + scroll * 0.0015) * pinch).clamp(0.6, 2.6);
        }
        if resp.double_clicked() {
            self.focus_target = None;
            self.base_yaw = START_YAW;
            self.pitch = START_PITCH;
            self.zoom = 1.0;
        }

        let mut focusing = false;
        if let Some((ty, tp)) = self.focus_target {
            let dy = angle_diff(self.base_yaw, ty);
            let dp = tp - self.pitch;
            if dy.abs() < 0.006 && dp.abs() < 0.006 {
                self.base_yaw = ty;
                self.pitch = tp;
                self.focus_target = None;
            } else {
                let k = 1.0 - (-9.0 * dt as f32).exp();
                self.base_yaw += dy * k;
                self.pitch += dp * k;
                focusing = true;
            }
        } else if !hovering && self.selected.is_none() {
            self.sway += dt;
        }

        let yaw = self.base_yaw + 0.5 * (self.sway * 0.35).sin() as f32;
        let view = View::new(yaw, self.pitch, rect, self.zoom);
        let size_k = self.zoom.sqrt();

        // --- The cloud: a backdrop glow, haze, then faint neurons. ---
        soft_glow(
            &painter,
            view.center + egui::vec2(0.0, 0.1 * view.unit),
            view.unit * 1.2,
            HAZE.gamma_multiply(if light { 0.10 } else { 0.16 }),
        );
        let cloud = self.cloud.as_ref().expect("built above");
        for &(p, r, a) in &cloud.haze {
            let (pos, s, d) = view.project(p);
            painter.circle_filled(pos, r * view.unit * s, HAZE.gamma_multiply(a * (0.45 + 0.55 * d)));
        }
        let dot_col = if light { Color32::from_rgb(96, 88, 190) } else { HAZE.lerp_to_gamma(Color32::WHITE, 0.25) };
        let projected: Vec<(Pos2, f32, f32)> = cloud.dots.iter().map(|&(p, _)| view.project(p)).collect();
        for &(a, b) in &cloud.links {
            let (pa, _, da) = projected[a];
            let (pb, _, db) = projected[b];
            let k = 0.06 + 0.10 * (da + db) * 0.5;
            painter.line_segment([pa, pb], Stroke::new(0.6_f32, dot_col.gamma_multiply(k)));
        }
        for (&(_, r), &(pos, s, d)) in cloud.dots.iter().zip(&projected) {
            painter.circle_filled(pos, r * s * size_k, dot_col.gamma_multiply(0.25 + 0.4 * d));
        }

        // --- Memories: project, hit-test, then draw far to near. ---
        let layout = self.layout.as_ref().expect("built above");
        struct Shown {
            node: usize,
            pos: Pos2,
            s: f32,
            d: f32,
            visible: bool,
            hit: bool,
        }
        let mut shown: Vec<Shown> = Vec::with_capacity(layout.nodes.len());
        let mut any_hit = false;
        for (i, n) in layout.nodes.iter().enumerate() {
            let (pos, s, d) = view.project(n.pos);
            let topic = &store.topics[n.topic];
            let visible = self.topic_visible(&topic.name);
            let hit = visible
                && topic
                    .memories
                    .iter()
                    .find(|m| m.id == n.id)
                    .is_some_and(|m| self.matches(&topic.name, &m.title, &m.text));
            any_hit |= hit;
            shown.push(Shown { node: i, pos, s, d, visible, hit });
        }

        let pointer = resp.hover_pos();
        let hovered: Option<usize> = pointer.and_then(|p| {
            shown
                .iter()
                .filter(|sh| sh.visible && sh.hit)
                .map(|sh| (sh.pos.distance(p), sh))
                // Slightly wider hit radius makes dots much easier to click.
                .filter(|(dist, sh)| *dist < 12.0 + 3.5 * sh.s)
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, sh)| sh.node)
        });
        let list_hovered_idx = list_hovered.and_then(|id| layout.nodes.iter().position(|n| n.id == id));

        if hovered.is_some() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        } else if resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        }
        let clicked_pick: Option<Option<u64>> = if resp.clicked() {
            match hovered {
                Some(i) => Some(Some(layout.nodes[i].id)),
                // A click on empty space clears the selection, returning to
                // the live browsable list (never throws away an edit).
                None if self.panel == Panel::View => Some(None),
                None => None,
            }
        } else {
            None
        };
        let preview_selected = match clicked_pick {
            Some(Some(id)) => Some(id),
            Some(None) => None,
            None => self.selected,
        };
        let selected_idx = preview_selected.and_then(|id| layout.nodes.iter().position(|n| n.id == id));

        for &(a, b) in &layout.links {
            let (sa, sb) = (&shown[a], &shown[b]);
            if !(sa.visible && sb.visible) {
                continue;
            }
            let col = topic_color(layout.nodes[a].topic);
            let k = if sa.hit && sb.hit { 0.18 + 0.30 * (sa.d + sb.d) * 0.5 } else { 0.05 };
            painter.line_segment([sa.pos, sb.pos], Stroke::new(0.9_f32, col.gamma_multiply(k)));
        }
        let mut order: Vec<&Shown> = shown.iter().filter(|sh| sh.visible).collect();
        order.sort_by(|a, b| a.d.total_cmp(&b.d));
        for sh in order {
            let n = &layout.nodes[sh.node];
            let col = topic_color(n.topic);
            let near = 0.45 + 0.55 * sh.d;
            let is_sel = preview_selected == Some(n.id);
            let is_hov = hovered == Some(sh.node) || list_hovered_idx == Some(sh.node);
            if !sh.hit {
                painter.circle_filled(sh.pos, 2.5 * sh.s * size_k, col.gamma_multiply(0.16));
                continue;
            }
            let glow_r = if is_sel || is_hov { 19.0 } else { 13.0 } * sh.s * size_k;
            let glow_a = if is_sel || is_hov { 0.65 } else { 0.42 * near };
            soft_glow(&painter, sh.pos, glow_r, col.gamma_multiply(glow_a));
            let r = if is_sel || is_hov { 6.0 } else { 4.1 } * sh.s * size_k;
            painter.circle_filled(sh.pos, r, col.gamma_multiply(0.58 + 0.42 * near));
            if is_sel || is_hov {
                let ring = if light { Color32::from_gray(30) } else { Color32::WHITE };
                painter.circle_stroke(sh.pos, r + 2.6, Stroke::new(1.6_f32, ring));
            }
        }

        // Floating title chip beside the hovered dot (from canvas OR list),
        // falling back to the selected dot so you always see where it sits.
        let label_idx = hovered.or(list_hovered_idx).or(selected_idx);
        if let Some(i) = label_idx
            && shown[i].visible
        {
            let n = &layout.nodes[i];
            if let Some(m) = store.topics[n.topic].memories.iter().find(|m| m.id == n.id) {
                let pad = egui::vec2(8.0, 4.0);
                let max_w = (rect.width() - 12.0 - pad.x * 2.0).clamp(24.0, 280.0);
                let galley = elided(ui, &m.title, egui::FontId::proportional(12.5), TEXT(), max_w);
                let mut chip = Rect::from_min_size(shown[i].pos + egui::vec2(12.0, -28.0), galley.size() + pad * 2.0);
                if chip.right() > rect.right() - 6.0 {
                    chip = chip.translate(egui::vec2(-(chip.width() + 24.0), 0.0));
                }
                if chip.left() < rect.left() + 6.0 {
                    chip = chip.translate(egui::vec2(rect.left() + 6.0 - chip.left(), 0.0));
                }
                if chip.top() < rect.top() + 6.0 {
                    chip = chip.translate(egui::vec2(0.0, 40.0));
                }
                painter.rect_filled(chip, CornerRadius::same(8), PANEL());
                painter.rect_stroke(chip, CornerRadius::same(8), Stroke::new(1.0_f32, topic_color(n.topic)), egui::StrokeKind::Inside);
                painter.galley(chip.min + pad, galley, TEXT());
            }
        }

        match clicked_pick {
            Some(Some(id)) => self.select_memory(id),
            Some(None) => {
                self.selected = None;
                self.focus_target = None;
                self.panel = Panel::Overview;
            }
            None => {}
        }

        // Empty or no-match overlay.
        if store.count() == 0 {
            let msg = painter.layout("No memories yet".to_string(), egui::FontId::proportional(15.0), TEXT(), rect.width() * 0.7);
            let how = match self.kind {
                MemoryKind::Main => {
                    "Turn on Remember across chats in AI Settings, and the AI will file what it learns \
                     here after each chat. You can also add one yourself with + New memory."
                }
                MemoryKind::Roleplay => {
                    "The AI writes memories here as the story unfolds. You can also add one yourself \
                     with + New memory."
                }
            };
            let sub = painter.layout(how.to_string(), egui::FontId::proportional(12.0), MUTED(), rect.width() * 0.7);
            let y = rect.bottom() - 24.0 - sub.size().y - msg.size().y - 6.0;
            painter.galley(egui::pos2(rect.center().x - msg.size().x / 2.0, y), msg.clone(), TEXT());
            painter.galley(egui::pos2(rect.center().x - sub.size().x / 2.0, y + msg.size().y + 6.0), sub, MUTED());
        } else if !any_hit && !self.search.trim().is_empty() {
            let text = format!("No memories match \"{}\"", self.search.trim());
            let msg = painter.layout(text, egui::FontId::proportional(13.5), TEXT(), rect.width() * 0.75);
            painter.galley(egui::pos2(rect.center().x - msg.size().x / 2.0, rect.bottom() - 48.0), msg, TEXT());
        }

        // Hint in the corner.
        painter.text(
            rect.left_bottom() + egui::vec2(12.0, -10.0),
            egui::Align2::LEFT_BOTTOM,
            if store.count() == 0 { "" } else { "Drag to turn · scroll to zoom · double-click to reset" },
            egui::FontId::proportional(11.0),
            MUTED().gamma_multiply(0.8),
        );

        // Animate smoothly while focusing or idling (~30 fps when idle, 60 fps when focusing).
        if focusing {
            ui.ctx().request_repaint();
        } else if !hovering && self.selected.is_none() {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));
        }
    }

    /// The right-hand panel: live browsable list (Brain mode overview), the
    /// selected memory, or a form.
    fn detail(&mut self, ui: &mut egui::Ui, store: &mut MemoryStore, entries: &[Entry], ask: &mut Option<String>) {
        ui.spacing_mut().item_spacing.y = 6.0;
        if store.load_failed {
            ui.label(egui::RichText::new("Memories couldn't be read").color(TEXT()).strong().size(14.0));
            ui.label(
                egui::RichText::new(match self.kind {
                    MemoryKind::Main => {
                        "They were probably saved on another computer or user account. They're left \
                         untouched; AI Settings → Memory can start fresh."
                    }
                    MemoryKind::Roleplay => {
                        "They were probably saved on another computer or user account. They're left \
                         untouched; AI Settings → Role play can start fresh."
                    }
                })
                .color(MUTED())
                .size(12.0),
            );
            return;
        }
        match self.panel {
            Panel::Overview => self.overview(ui, store, entries),
            Panel::View => self.view(ui, store, entries, ask),
            Panel::Edit => self.edit(ui, store),
            Panel::ConfirmDelete => self.confirm_delete(ui, store),
            Panel::New => self.new_form(ui, store),
        }
    }

    fn overview(&mut self, ui: &mut egui::Ui, store: &MemoryStore, entries: &[Entry]) {
        if self.mode == ViewMode::List {
            ui.add_space(24.0);
            ui.label(
                egui::RichText::new("Pick a memory on the left to read, edit, or ask about it.")
                    .color(MUTED())
                    .size(13.0),
            );
            return;
        }
        self.list_header(ui, store, entries.len());
        ui.add_space(4.0);
        self.memory_list(ui, store, entries, false);
    }

    fn view(&mut self, ui: &mut egui::Ui, store: &MemoryStore, entries: &[Entry], ask: &mut Option<String>) {
        let Some((ti, mi)) = self.selected.and_then(|id| find(store, id)) else {
            self.panel = Panel::Overview;
            return;
        };

        // Top navigation bar: Back to list (in Brain mode) + Prev / Next stepping.
        let pos_in_list = entries.iter().position(|e| Some(e.id) == self.selected);
        ui.horizontal(|ui| {
            if self.mode == ViewMode::Brain
                && ui
                    .add(egui::Button::new(egui::RichText::new("← All memories").color(ACCENT1()).size(12.0)).frame(false))
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .clicked()
            {
                self.selected = None;
                self.focus_target = None;
                self.panel = Panel::Overview;
            }
            if let Some(pos) = pos_in_list
                && entries.len() > 1
            {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if ui
                        .add(egui::Button::new(egui::RichText::new("▶").color(MUTED()).size(11.5)).frame(false))
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text("Next memory (Down arrow)")
                        .clicked()
                    {
                        self.select_memory(entries[(pos + 1) % entries.len()].id);
                    }
                    ui.label(egui::RichText::new(format!("{} / {}", pos + 1, entries.len())).color(MUTED()).size(11.5));
                    if ui
                        .add(egui::Button::new(egui::RichText::new("◀").color(MUTED()).size(11.5)).frame(false))
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text("Previous memory (Up arrow)")
                        .clicked()
                    {
                        let prev = (pos + entries.len() - 1) % entries.len();
                        self.select_memory(entries[prev].id);
                    }
                });
            }
        });
        crate::settings::row_sep(ui);

        let Some((ti, mi)) = self.selected.and_then(|id| find(store, id)).or(Some((ti, mi))) else {
            return;
        };
        let topic = &store.topics[ti];
        let m = &topic.memories[mi];
        ui.horizontal_wrapped(|ui| {
            chip(ui, topic_color(ti), &topic.name);
            let when = if m.updated > m.created {
                format!("Updated {}", format_date(m.updated))
            } else {
                format!("Saved {}", format_date(m.created))
            };
            let who = match (m.by_ai, self.kind) {
                (false, _) => "added by you".to_string(),
                (true, MemoryKind::Main) => "by the AI".to_string(),
                (true, MemoryKind::Roleplay) => format!("by {}", self.ai_name),
            };
            ui.add(egui::Label::new(egui::RichText::new(format!("{when} · {who}")).color(MUTED()).size(11.5)).wrap());
        });
        ui.add_space(6.0);
        ui.label(egui::RichText::new(&m.title).color(TEXT()).font(crate::settings::bold(16.0)));
        if !m.text.is_empty() {
            ui.add_space(4.0);
            ui.add(egui::Label::new(egui::RichText::new(&m.text).color(TEXT().gamma_multiply(0.88)).size(13.0)).wrap());
        }
        if let Some(name) = &m.image {
            ui.add_space(6.0);
            if let Some(tex) = self.thumbs.get(name) {
                let size = tex.size_vec2();
                let scale = (ui.available_width() / size.x.max(1.0)).min(260.0 / size.y.max(1.0)).min(1.0);
                ui.add(egui::Image::new(tex).fit_to_exact_size(size * scale).corner_radius(CornerRadius::same(12)));
                ui.add_space(2.0);
            }
            ui.horizontal(|ui| {
                ui.add(
                    egui::Image::new(egui::include_image!("../icons/image.svg"))
                        .fit_to_exact_size(egui::vec2(14.0, 14.0))
                        .tint(MUTED()),
                );
                ui.add(
                    egui::Label::new(
                        egui::RichText::new("About a picture in the album (forgetting this deletes it)")
                            .color(MUTED())
                            .size(11.5),
                    )
                    .wrap(),
                );
            });
        }
        ui.add_space(14.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
            if crate::settings::accent_button(ui, "Ask about this")
                .on_hover_text("Put a question about this memory in the chat box")
                .clicked()
            {
                *ask = Some(match self.kind {
                    // The topic helps the model look up the right memories.
                    MemoryKind::Main => format!("What do you remember about \"{}\" ({})?", m.title, topic.name),
                    MemoryKind::Roleplay => format!("Do you remember this: \"{}\"?", m.title),
                });
            }
            if crate::settings::button(ui, "Edit").clicked() {
                self.draft_title.clone_from(&m.title);
                self.draft_text.clone_from(&m.text);
                self.panel = Panel::Edit;
            }
            if crate::settings::button(ui, "Forget").clicked() {
                self.panel = Panel::ConfirmDelete;
            }
        });
    }

    fn edit(&mut self, ui: &mut egui::Ui, store: &mut MemoryStore) {
        let Some((ti, _)) = self.selected.and_then(|id| find(store, id)) else {
            self.panel = Panel::Overview;
            return;
        };
        caption(ui, "EDIT MEMORY");
        field_label(ui, "Title");
        crate::settings::pill_field(ui, f32::INFINITY, crate::emoji::TextEdit::singleline(&mut self.draft_title));
        field_label(ui, "Details");
        crate::settings::well_box(ui, crate::emoji::TextEdit::multiline(&mut self.draft_text).desired_rows(6));
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            let ok = !self.draft_title.trim().is_empty();
            if crate::scan::pill(ui, "Save", crate::scan::Pill::Accent, None, ok).clicked() {
                if let Some(id) = self.selected {
                    store.update(ti, id, &self.draft_title, &self.draft_text);
                }
                self.panel = Panel::View;
            }
            if crate::settings::button(ui, "Cancel").clicked() {
                self.panel = Panel::View;
            }
        });
    }

    fn confirm_delete(&mut self, ui: &mut egui::Ui, store: &mut MemoryStore) {
        let Some((ti, mi)) = self.selected.and_then(|id| find(store, id)) else {
            self.panel = Panel::Overview;
            return;
        };
        let title = store.topics[ti].memories[mi].title.clone();
        caption(ui, "FORGET THIS MEMORY?");
        ui.label(egui::RichText::new(&title).color(TEXT()).font(crate::settings::bold(14.5)));
        ui.label(
            egui::RichText::new("The AI won't remember it in future chats. This can't be undone.")
                .color(MUTED())
                .size(12.0),
        );
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            if crate::settings::danger_button(ui, "Forget").clicked() {
                if let Some(id) = self.selected.take() {
                    self.forgotten = store.delete(ti, id);
                }
                self.focus_target = None;
                self.panel = Panel::Overview;
            }
            if crate::settings::button(ui, "Cancel").clicked() {
                self.panel = Panel::View;
            }
        });
    }

    fn new_form(&mut self, ui: &mut egui::Ui, store: &mut MemoryStore) {
        caption(ui, "NEW MEMORY");
        field_label(ui, "Topic");
        const NEW: &str = "\u{0}new";
        let shown = if self.draft_topic == NEW || self.draft_topic.is_empty() {
            "New topic…".to_string()
        } else {
            self.draft_topic.clone()
        };
        // Role play offers its categories even before they have memories.
        let mut choices: Vec<String> = store.topics.iter().map(|t| t.name.clone()).collect();
        if self.kind == MemoryKind::Roleplay {
            for t in crate::roleplay::TOPICS {
                if store.find_topic(t).is_none() {
                    choices.push(t.to_string());
                }
            }
        }
        crate::settings::pill_combo(ui, "memory_new_topic", f32::INFINITY, &shown, |ui| {
            let names = choices.iter().map(|n| (n.as_str(), n.as_str())).chain([(NEW, "New topic…")]);
            for (value, name) in names {
                if crate::settings::dropdown_option(ui, name, None, None, self.draft_topic == value).clicked() {
                    self.draft_topic = value.to_string();
                    ui.close();
                }
            }
        });
        let new_topic = self.draft_topic == NEW || self.draft_topic.is_empty();
        if new_topic {
            crate::settings::pill_field(
                ui,
                f32::INFINITY,
                crate::emoji::TextEdit::singleline(&mut self.draft_new_topic).hint_text("Topic name, e.g. a project"),
            );
        }
        field_label(ui, "Title");
        crate::settings::pill_field(
            ui,
            f32::INFINITY,
            crate::emoji::TextEdit::singleline(&mut self.draft_title).hint_text("A short headline"),
        );
        field_label(ui, "Details");
        crate::settings::well_box(
            ui,
            crate::emoji::TextEdit::multiline(&mut self.draft_text).hint_text("What should the AI remember?").desired_rows(5),
        );
        ui.add_space(8.0);
        let topic = if new_topic { self.draft_new_topic.trim().to_string() } else { self.draft_topic.clone() };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            let ok = !topic.is_empty() && !self.draft_title.trim().is_empty();
            if crate::scan::pill(ui, "Save", crate::scan::Pill::Accent, None, ok).clicked()
                && let Some((_, id)) = store.add(&topic, &self.draft_title, &self.draft_text)
            {
                self.layout = Some(build_layout(store));
                self.select_memory(id);
            }
            if crate::settings::button(ui, "Cancel").clicked() {
                self.panel = Panel::Overview;
            }
        });
    }
}

/// A kept picture as a square tile: the middle of it, filling `rect` (not
/// fitted), or a quiet blank while it decodes.
fn picture_tile(ui: &egui::Ui, rect: Rect, tex: Option<&egui::TextureHandle>, radius: CornerRadius) {
    match tex {
        Some(tex) => {
            let size = tex.size_vec2();
            let short = size.x.min(size.y);
            let uv = Rect::from_center_size(
                egui::pos2(0.5, 0.5),
                egui::vec2(short / size.x.max(1.0), short / size.y.max(1.0)),
            );
            egui::Image::new(tex).uv(uv).corner_radius(radius).paint_at(ui, rect);
        }
        None => {
            ui.painter().rect_filled(rect, radius, TEXT().gamma_multiply(0.06));
        }
    }
    ui.painter().rect_stroke(rect, radius, Stroke::new(1.0_f32, TEXT().gamma_multiply(0.08)), egui::StrokeKind::Inside);
}

/// The back button in the window's top-left corner: the close button's quiet
/// circle, holding a left arrow (the app's right arrow, mirrored). True when
/// clicked.
fn back_button(ui: &mut egui::Ui) -> bool {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, "Back"));
    let resp = resp.on_hover_text("Back to AI Settings").on_hover_cursor(egui::CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let hot = resp.hovered() || resp.has_focus();
        if hot {
            ui.painter().circle_filled(rect.center(), 14.0, TEXT().gamma_multiply(0.08));
        }
        let tint = crate::theme::icon_tint(if hot { TEXT() } else { MUTED() });
        let at = Rect::from_center_size(rect.center(), egui::vec2(18.0, 18.0));
        egui::Image::new(egui::include_image!("../icons/arrow_right_alt.svg"))
            .uv(Rect::from_min_max(egui::pos2(1.0, 0.0), egui::pos2(0.0, 1.0)))
            .tint(tint)
            .paint_at(ui, at);
    }
    resp.clicked()
}

/// A small uppercase caption, like the Settings section headers.
fn caption(ui: &mut egui::Ui, text: &str) {
    ui.label(egui::RichText::new(text).color(MUTED()).strong().size(11.0));
}

fn field_label(ui: &mut egui::Ui, text: &str) {
    ui.add_space(2.0);
    ui.label(egui::RichText::new(text).color(TEXT()).size(12.5));
}

/// A rounded topic chip: tinted fill, coloured name — cut short to fit the
/// row (whole in the tooltip).
fn chip(ui: &mut egui::Ui, color: Color32, label: &str) {
    let max_w = (ui.available_width() - 16.0).max(24.0);
    let galley = elided(ui, label, egui::FontId::proportional(11.5), color, max_w);
    let size = galley.size() + egui::vec2(16.0, 6.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::hover());
    if galley.elided {
        resp.on_hover_text(label);
    }
    ui.painter().rect_filled(rect, CornerRadius::same(10), color.gamma_multiply(0.16));
    ui.painter().galley(rect.min + egui::vec2(8.0, 3.0), galley, color);
}

/// A topic filter pill: colour dot + name + count; highlighted when active.
/// A long name is cut short (whole in the tooltip).
fn pill(ui: &mut egui::Ui, color: Color32, name: &str, count: usize, on: bool, tip: &str) -> egui::Response {
    let text_col = if on { TEXT() } else { MUTED() };
    let font = egui::FontId::proportional(12.0);
    let name = elided(ui, name, font.clone(), text_col, 180.0);
    let count = ui.painter().layout_no_wrap(count.to_string(), font, text_col);
    let gap = 7.0;
    let size = egui::vec2(name.size().x + gap + count.size().x + 30.0, 24.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let painter = ui.painter();
    if on {
        painter.rect_filled(rect, CornerRadius::same(12), color.gamma_multiply(0.16));
    }
    let edge = if on { color.gamma_multiply(0.60) } else { EDGE() };
    painter.rect_stroke(rect, CornerRadius::same(12), Stroke::new(1.0_f32, edge), egui::StrokeKind::Inside);
    painter.circle_filled(
        egui::pos2(rect.left() + 13.0, rect.center().y),
        4.0,
        if on { color } else { color.gamma_multiply(0.50) },
    );
    let full_tip = if name.elided { format!("{} — {tip}", name.text()) } else { tip.to_string() };
    let x = rect.left() + 22.0;
    let count_x = x + name.size().x + gap;
    painter.galley(egui::pos2(x, rect.center().y - name.size().y / 2.0), name, text_col);
    painter.galley(egui::pos2(count_x, rect.center().y - count.size().y / 2.0), count, text_col);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(full_tip)
}

/// `text` on one line, cut short with "…" past `max_w`.
fn elided(ui: &mut egui::Ui, text: &str, font: egui::FontId, color: Color32, max_w: f32) -> std::sync::Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::simple_singleline(text.to_string(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(max_w);
    ui.fonts_mut(|f| f.layout_job(job))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every anchor sits inside the brain, so topics start in the volume.
    #[test]
    fn anchors_are_inside_the_brain() {
        for a in ANCHORS {
            assert!(depth_in_brain(a).is_some(), "anchor {a:?} is outside the brain");
        }
    }

    /// Focusing on any brain anchor swings it to the front side of the view.
    #[test]
    fn focus_angles_bring_node_to_front() {
        let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(500.0, 500.0));
        for a in ANCHORS {
            let (yaw, pitch) = focus_angles(a);
            let view = View::new(yaw, pitch, rect, 1.0);
            let (pos, _, nearness) = view.project(a);
            assert!(nearness > 0.5, "anchor {a:?} should face front, got nearness={nearness}");
            assert!((pos.x - view.center.x).abs() < 2.0, "anchor {a:?} should centre horizontally: {pos:?}");
        }
    }

    /// Role play opens in List view by default while Main opens in 3D Brain,
    /// and search matches across topic names, titles, and details.
    #[test]
    fn roleplay_opens_in_list_and_searches_topics() {
        let mut map = MapState::default();
        map.show(MemoryKind::Roleplay);
        assert_eq!(map.mode, ViewMode::List);
        map.search = "promises".into();
        assert!(map.matches("Promises", "Harbour vow", "Keep the lantern lit."));
        assert!(map.matches("Story", "Promises kept", ""));
        assert!(!map.matches("Story", "Harbour", "Foggy morning"));

        map.show(MemoryKind::Main);
        assert_eq!(map.mode, ViewMode::Brain);
    }

    /// "Ask about this" never clobbers a typed draft.
    #[test]
    fn ask_keeps_the_draft() {
        let mut draft = String::new();
        add_question(&mut draft, "What do you remember?");
        assert_eq!(draft, "What do you remember?");
        let mut draft = " \n".to_string();
        add_question(&mut draft, "Q?");
        assert_eq!(draft, "Q?");
        let mut draft = "Half a thought \n".to_string();
        add_question(&mut draft, "Q?");
        assert_eq!(draft, "Half a thought\nQ?");
    }

    /// The map keeps clear of the top bar and the chat's input card, and its
    /// room never turns inside out when they leave none.
    #[test]
    fn room_clears_the_bar_and_the_card() {
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1366.0, 768.0));
        let card = Rect::from_min_max(egui::pos2(300.0, 680.0), egui::pos2(1060.0, 754.0));
        let room = map_room(screen, 102.0, Some(card));
        assert!(room.top() >= 102.0 && room.bottom() <= card.top(), "{room:?}");
        assert!(room.left() >= screen.left() && room.right() <= screen.right(), "{room:?}");
        let room = map_room(screen, 102.0, None);
        assert!(room.bottom() <= screen.bottom(), "{room:?}");
        let squashed = Rect::from_min_max(egui::pos2(300.0, 90.0), egui::pos2(1060.0, 160.0));
        let room = map_room(screen, 102.0, Some(squashed));
        assert!(room.height() >= 0.0 && room.width() >= 0.0, "{room:?}");
    }

    /// The cloud is the same every run (seeded) and fills its quota.
    #[test]
    fn cloud_is_deterministic() {
        let (a, b) = (build_cloud(), build_cloud());
        assert!(a.haze.len() >= 410, "haze: {}", a.haze.len());
        assert!(a.dots.len() >= 295, "dots: {}", a.dots.len());
        assert_eq!(a.haze[17].0, b.haze[17].0);
    }
}
