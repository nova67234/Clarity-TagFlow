//! Gallery view — a full-window masonry grid of the open folder's images, shown
//! instead of the three panels when the "Gallery" layout is picked in the
//! Appearance settings. Just the images themselves (no overlays or badges),
//! packed into balanced columns of varying heights. Clicking a tile selects that
//! image and opens it in a popup (`gallery_detail`). Similar images looked for
//! from there are shown here too, under the one they're like.
//!
//! Like the left browser, decoding is lazy: only tiles inside the viewport request
//! their thumbnail. Tile heights follow each image's aspect ratio once known, so
//! the layout settles as thumbnails load.

use std::path::{Path, PathBuf};

use eframe::egui;
use egui::{CornerRadius, Margin, Stroke};

use crate::image_cache::{Cached, ImageCache};
use crate::theme::*;

/// Gap between tiles, both within a column and between columns.
const GAP: f32 = 12.0;
/// Rounded-corner radius of each tile.
const CORNER: u8 = 10;
/// Aspect (h/w) assumed for a tile whose thumbnail hasn't decoded yet.
const DEFAULT_ASPECT: f32 = 1.0;

/// Render the gallery into a central panel filling the area below the top bar.
/// `keep_place`: the list changed in place this frame (Live file updates) —
/// the view stays where it is. Returns the index of a clicked image (to open
/// in the detail popup), if any, and what a tile's right-click menu asked for
/// (the left browser's menu).
#[allow(clippy::too_many_arguments)]
pub fn show(
    ui: &mut egui::Ui,
    images: &[PathBuf],
    filtered: &[usize],
    selected: Option<usize>,
    thumbs: &mut ImageCache,
    video_thumbs: &mut crate::video::VideoThumbs,
    video_previews: &mut crate::video::VideoPreviews,
    favorites: &mut crate::favorites::Favorites,
    // Target tile/column width, driven by the Thumbnail-size setting.
    target_col_w: f32,
    keep_place: bool,
) -> (Option<usize>, crate::left_browser::TileAction) {
    let mut clicked = None;
    let mut action = crate::left_browser::TileAction::None;
    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(BG())
                .inner_margin(Margin { left: 12, right: 12, top: 4, bottom: 12 }),
        )
        .show_inside(ui, |ui| {
            if filtered.is_empty() {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        egui::RichText::new("Open a folder to see the gallery")
                            .size(18.0)
                            .color(MUTED()),
                    );
                });
                return;
            }

            // Start at the very top whenever a different image list arrives (new
            // folder, search/filter change). egui remembers the scroll offset per
            // widget id — across folder changes and even app restarts — so without
            // this the gallery opens wherever the previous list was left.
            let list_changed = list_changed(ui.ctx(), images, filtered);

            let mut scroll = egui::ScrollArea::vertical().auto_shrink([false, false]);
            // ...unless files joined or left the same folder (`keep_place`).
            if list_changed && !keep_place {
                scroll = scroll.vertical_scroll_offset(0.0);
            }
            // Widen into the panel's right margin so the scrollbar sits on the
            // panel edge instead of over the last column, then narrow the
            // content back so tiles stay clear of the bar (same treatment as
            // the left browser).
            let mut scroll_ui = crate::edge_scroll_ui(ui, SCROLL_GUTTER);
            // Lay the tiles out first (cheap arithmetic) so the scroll anchor
            // below can correct this frame.
            let avail = scroll_ui.available_width() - SCROLL_GUTTER;
            let mut drawn = Drawn { thumbs, video_thumbs, video_previews, favorites };
            let (columns, tiles) = masonry(&drawn, images, filtered, avail, target_col_w);

            // Scroll anchoring, as in the left browser: tiles above the view
            // change height as their thumbnails decode, and Live file updates
            // add and remove tiles. The selected tile while it's in view, else
            // the top visible one, keeps its place on screen (found by file).
            let anchor_id = egui::Id::new("gallery_scroll_anchor");
            let prev: Option<(PathBuf, usize, f32, f32)> = ui.data(|d| d.get_temp(anchor_id));
            if (!list_changed || keep_place)
                && let Some((path, k, old_top, old_scroll)) = prev
                && let Some(top) = anchor_top(images, &tiles, &path, k)
                && (top - old_top).abs() > 0.5
            {
                scroll = scroll.vertical_scroll_offset((old_scroll + top - old_top).max(0.0));
            }

            scroll.show_viewport(&mut scroll_ui, |ui, viewport| {
                    // The selected tile if it's in view, else the top visible
                    // tile → next frame's anchor.
                    let in_view = |(_, (_, top, h)): &(usize, &Tile)| {
                        top + h > viewport.min.y && *top < viewport.max.y
                    };
                    let chosen = tiles
                        .iter()
                        .enumerate()
                        .find(|(_, (i, ..))| Some(*i) == selected)
                        .filter(in_view)
                        .or_else(|| tiles.iter().enumerate().filter(in_view).min_by(|a, b| a.1.1.total_cmp(&b.1.1)));
                    if let Some((k, &(i, top, _))) = chosen {
                        ui.data_mut(|d| d.insert_temp(anchor_id, (images[i].clone(), k, top, viewport.min.y)));
                    }
                    ui.set_max_width(ui.available_width() - SCROLL_GUTTER);
                    clicked = tiles_ui(ui, &mut drawn, images, &columns, selected, &mut action, |_| None);
                });
        });
    (clicked, action)
}

/// Room beside the tiles for the scroll bar.
const SCROLL_GUTTER: f32 = 12.0;

/// What the tiles are drawn from.
pub struct Drawn<'a> {
    pub thumbs: &'a mut ImageCache,
    pub video_thumbs: &'a mut crate::video::VideoThumbs,
    pub video_previews: &'a mut crate::video::VideoPreviews,
    pub favorites: &'a mut crate::favorites::Favorites,
}

/// True when the gallery's list isn't the one it was asked about last.
fn list_changed(ctx: &egui::Context, images: &[PathBuf], filtered: &[usize]) -> bool {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    filtered.len().hash(&mut h);
    if let Some(&f) = filtered.first() {
        images[f].hash(&mut h);
    }
    if let Some(&l) = filtered.last() {
        images[l].hash(&mut h);
    }
    let sig = h.finish();
    ctx.data_mut(|d| {
        let prev = d.get_temp::<u64>(egui::Id::new("gallery_list_sig"));
        d.insert_temp(egui::Id::new("gallery_list_sig"), sig);
        prev != Some(sig)
    })
}

/// Files joined or left the list while the gallery wasn't on show (similar
/// images were): it's where it was left when it's back.
pub fn keep_place(ctx: &egui::Context, images: &[PathBuf], filtered: &[usize]) {
    list_changed(ctx, images, filtered);
}

/// A tile: which image, where it starts in its column and how tall it is.
type Tile = (usize, f32, f32);

/// Masonry: place each image into the currently-shortest column. Comes back
/// with the images of each column, and every tile in the list's order.
fn masonry(drawn: &Drawn, images: &[PathBuf], list: &[usize], width: f32, target_col_w: f32) -> (Vec<Vec<usize>>, Vec<Tile>) {
    let target = target_col_w.clamp(120.0, 400.0);
    let ncols = (((width + GAP) / (target + GAP)).floor() as usize).max(1);
    let col_w = (width - GAP * (ncols as f32 - 1.0)) / ncols as f32;
    let mut columns: Vec<Vec<usize>> = vec![Vec::new(); ncols];
    let mut heights = vec![0.0f32; ncols];
    let mut tiles = Vec::with_capacity(list.len());
    for &i in list {
        let h = col_w * aspect_of(drawn.thumbs, drawn.video_thumbs, &images[i]);
        let c = shortest(&heights);
        columns[c].push(i);
        tiles.push((i, heights[c], h));
        heights[c] += h + GAP;
    }
    (columns, tiles)
}

/// The tiles of `columns`, each with its right-click menu and what `tip` says
/// about it. The one that was clicked comes back.
fn tiles_ui(
    ui: &mut egui::Ui,
    drawn: &mut Drawn,
    images: &[PathBuf],
    columns: &[Vec<usize>],
    selected: Option<usize>,
    action: &mut crate::left_browser::TileAction,
    tip: impl Fn(usize) -> Option<String>,
) -> Option<usize> {
    let mut clicked = None;
    ui.spacing_mut().item_spacing = egui::vec2(GAP, GAP);
    ui.columns(columns.len(), |cols| {
        for (column, col_ui) in columns.iter().zip(cols) {
            for &i in column {
                let path = &images[i];
                let a = aspect_of(drawn.thumbs, drawn.video_thumbs, path);
                let w = col_ui.available_width();
                let (rect, _) = col_ui.allocate_exact_size(egui::vec2(w, w * a), egui::Sense::hover());
                // Keyed by file, not by place: if the list shifts while a
                // tile's right-click menu is open, the menu stays with the
                // file it was opened on.
                let id = egui::Id::new(("gallery_tile", path));
                let mut resp = col_ui.interact(rect, id, egui::Sense::click());

                // Only decode/paint tiles actually in view (lazy).
                if col_ui.is_rect_visible(rect) {
                    let is_fav = drawn.favorites.is_favorite(path);
                    tile(col_ui, drawn, path, rect, selected == Some(i), is_fav);
                    if let Some(liked) = drawn.favorites.ai_opinion(path) {
                        crate::left_browser::ai_badge(col_ui, rect, liked);
                    }
                    crate::left_browser::tile_menu(&resp, path, i, is_fav, drawn.favorites, action);
                } else {
                    col_ui.painter().rect_filled(rect, CornerRadius::same(CORNER), FIELD());
                }
                if resp.hovered() {
                    col_ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    if let Some(tip) = tip(i) {
                        resp = resp.on_hover_text(tip);
                    }
                }
                if resp.clicked() {
                    // Open the detail popup for this image.
                    clicked = Some(i);
                }
            }
        }
    });
    clicked
}

/// What was done where the gallery shows similar images.
#[derive(Default)]
pub struct SimilarDone {
    /// This image was clicked.
    pub clicked: Option<PathBuf>,
    /// What a right-click menu asked for: its place is the one in
    /// [`crate::similar::Similar::images`].
    pub action: Option<crate::left_browser::TileAction>,
    pub back: bool,
}

/// The gallery while it shows similar images: the image they're like on top,
/// from `viewer` (the big ones), a line, and the ones found as the gallery's
/// tiles, most alike first. `selected` has the ring.
pub fn show_similar(
    ui: &mut egui::Ui,
    similar: &mut crate::similar::Similar,
    mut drawn: Drawn,
    viewer: &mut ImageCache,
    selected: Option<&Path>,
    target_col_w: f32,
) -> SimilarDone {
    let mut done = SimilarDone::default();
    let fresh = similar.take_fresh();
    let (images, alike): (Vec<PathBuf>, Vec<f32>) = similar.images().map(|(p, a)| (p.clone(), a)).unzip();
    let Some(image) = images.first() else { return done };
    let found: Vec<usize> = (1..images.len()).collect();
    let selected = selected.and_then(|s| found.iter().copied().find(|&i| images[i] == s));
    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(BG())
                .inner_margin(Margin { left: 12, right: 12, top: 4, bottom: 12 }),
        )
        .show_inside(ui, |ui| {
            done.back = similar.heading(ui);
            ui.add_space(10.0);
            let mut scroll_ui = crate::edge_scroll_ui(ui, SCROLL_GUTTER);
            // Each search keeps its own place, for Back.
            let mut scroll = egui::ScrollArea::vertical()
                .id_salt(("gallery_similar", image))
                .auto_shrink([false, false]);
            if fresh {
                scroll = scroll.vertical_scroll_offset(0.0);
            }
            let room = scroll_ui.available_height();
            scroll.show(&mut scroll_ui, |ui| {
                ui.set_max_width(ui.available_width() - SCROLL_GUTTER);
                ui.spacing_mut().item_spacing = egui::Vec2::ZERO;
                let mut action = crate::left_browser::TileAction::None;
                if asked_about(ui, &mut drawn, viewer, image, room, &mut action) {
                    done.clicked = Some(image.clone());
                }
                ui.add_space(18.0);
                let (line, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover());
                // (Stronger than the cards' lines: it's on the bare background.)
                ui.painter().hline(line.x_range(), line.center().y, Stroke::new(1.5_f32, TEXT().gamma_multiply(0.35)));
                ui.add_space(18.0);

                let (columns, _) = masonry(&drawn, &images, &found, ui.available_width(), target_col_w);
                let tip = |i: usize| Some(format!("{} alike", crate::similar::percent(alike[i])));
                if let Some(i) = tiles_ui(ui, &mut drawn, &images, &columns, selected, &mut action, tip) {
                    done.clicked = Some(images[i].clone());
                }
                done.action = Some(action);
            });
        });
    done
}

/// The image similar ones are shown for, in the middle and as tall as leaves
/// some of those in view; `room` is the height there is. True when clicked.
fn asked_about(
    ui: &mut egui::Ui,
    drawn: &mut Drawn,
    viewer: &mut ImageCache,
    path: &Path,
    room: f32,
    action: &mut crate::left_browser::TileAction,
) -> bool {
    let aspect = viewer.aspect(path).or_else(|| drawn.thumbs.aspect(path)).unwrap_or(DEFAULT_ASPECT).max(0.01);
    let h = (room * 0.48).clamp(160.0, 640.0).min(ui.available_width() * aspect);
    let (row, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), h), egui::Sense::hover());
    let rect = egui::Rect::from_center_size(row.center(), egui::vec2(h / aspect, h));
    let resp = ui.interact(rect, egui::Id::new(("gallery_tile", path)), egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let radius = CornerRadius::same(CORNER);
        let now = ui.input(|i| i.time);
        let (big, animated) = match viewer.request(path, now) {
            Cached::Ready(tex) => (Some(tex), false),
            Cached::Animated(tex) => (Some(tex), true),
            Cached::Loading | Cached::Failed => (None, false),
        };
        // Its thumbnail until then.
        let tex = big.or_else(|| match drawn.thumbs.request(path, now) {
            Cached::Ready(tex) | Cached::Animated(tex) => Some(tex),
            Cached::Loading | Cached::Failed => None,
        });
        match tex {
            Some(tex) => egui::Image::from_texture(&tex).corner_radius(radius).paint_at(ui, rect),
            None => {
                ui.painter().rect_filled(rect, radius, FIELD());
            }
        }
        if animated {
            // A GIF goes on playing (see the viewer).
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(16));
        }
        let is_fav = drawn.favorites.is_favorite(path);
        if is_fav {
            heart_badge(ui, rect);
        }
        crate::left_browser::tile_menu(&resp, path, 0, is_fav, drawn.favorites, action);
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}

/// Where the anchor tile (`path`, `k`th in the list last frame) starts now:
/// it's checked where it was first, then looked for (the list changed).
fn anchor_top(images: &[PathBuf], tiles: &[Tile], path: &Path, k: usize) -> Option<f32> {
    let is = |t: &&Tile| images[t.0] == path;
    tiles.get(k).filter(is).or_else(|| tiles.iter().find(is)).map(|t| t.1)
}

/// The floating search/filter pill shown over the Gallery in the bottom-right
/// corner: a frameless "Search tag…" field plus a settings gear that opens the
/// gallery filters (media type + thumbnail size). Movable (drag the pill
/// background), but unlike the other popups its position is remembered as an
/// OFFSET FROM THE BOTTOM-RIGHT CORNER, not an absolute point — so it always
/// starts in the corner and stays put relative to it when the app window is
/// resized. Returns `true` when the search text or media filter changed so the
/// app re-filters.
pub fn search_pill(
    ctx: &egui::Context,
    search: &mut String,
    settings: &mut crate::settings::Settings,
) -> bool {
    let mut changed = false;
    let pill_w = 320.0;
    let pill_h = 46.0;
    let screen = ctx.content_rect();

    // Gap between the pill's bottom-right corner and the screen's. Persisted
    // (egui memory) when the user drags the pill; clamped so a shrunken window
    // can never strand it off-screen.
    let off_id = egui::Id::new("gallery_search_pill_offset");
    let default_off = egui::vec2(18.0, 18.0);
    let off = if crate::movable_popups() {
        ctx.data_mut(|d| *d.get_persisted_mut_or(off_id, default_off))
    } else {
        default_off
    };
    let max_off = (screen.size() - egui::vec2(pill_w, pill_h)).max(egui::Vec2::ZERO);
    let off = off.clamp(egui::Vec2::ZERO, max_off);

    // Last frame's measured pill size (egui auto-sizes the window); the
    // constants are only the first-frame estimate.
    let size_id = egui::Id::new("gallery_search_pill_size");
    let size = ctx
        .data(|d| d.get_temp::<egui::Vec2>(size_id))
        .unwrap_or(egui::vec2(pill_w, pill_h));

    // Only assert the position when the target really moved (first frame,
    // app-window resize, drag, clamp), and with a 1px tolerance. Re-asserting
    // every frame — or chasing sub-pixel rounding — makes egui treat the window
    // as perpetually moving and repaint forever; under a gallery full of
    // thumbnails/video tiles that runaway loop can exhaust the whole machine.
    let desired = screen.max - size - off;
    let anchor_id = egui::Id::new("gallery_search_pill_anchor");
    let last = ctx.data(|d| d.get_temp::<egui::Pos2>(anchor_id));
    let assert_pos =
        last.is_none_or(|l| (l.x - desired.x).abs() > 1.0 || (l.y - desired.y).abs() > 1.0);
    if assert_pos {
        ctx.data_mut(|d| d.insert_temp(anchor_id, desired));
    }

    let mut win = egui::Window::new("")
        .id(egui::Id::new("gallery_search_pill"))
        .title_bar(false)
        .resizable(false)
        .collapsible(false)
        .movable(crate::movable_popups());
    if assert_pos {
        win = win.current_pos(desired);
    }
    let resp = win
        .frame(
            egui::Frame::new()
                .fill(FLOAT())
                // Half the pill height → fully rounded ends, like the mock.
                .corner_radius(CornerRadius::same((pill_h / 2.0) as u8))
                .inner_margin(Margin::symmetric(16, 8))
                .stroke(Stroke::new(1.0_f32, EDGE()))
                .shadow(egui::epaint::Shadow {
                    offset: [0, 4],
                    blur: 16,
                    spread: 0,
                    color: egui::Color32::from_black_alpha(120),
                }),
        )
        .show(ctx, |ui| {
            ui.set_width(pill_w - 32.0);
            // The pill's content rect — the Filter Settings popup anchors to this
            // (not the gear) so it opens centred over the search bar.
            let pill_rect = ui.max_rect();
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                // Gear first in a right-to-left layout so it pins to the right
                // end; the search field then fills the rest.
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let gear = egui::include_image!("../icons/settings.svg");
                    let gear_resp = crate::svg_button(
                        ui,
                        gear,
                        "Gallery filters",
                        18.0,
                        crate::theme::icon_tint(MUTED()),
                    );
                    // The filters popup opens UPWARD (the pill sits at the
                    // bottom of the screen). Identical to the left panel's
                    // Filter Settings — same shared panel, card frame and
                    // switch rows. (Thumbnail size lives in the main Settings →
                    // Browser only.)
                    egui::Popup::from_toggle_button_response(&gear_resp)
                        // Anchor to the whole pill and centre-align above it, so
                        // the popup lines up with the middle of the search bar.
                        .anchor(pill_rect)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .align(egui::RectAlign::TOP)
                        .gap(12.0)
                        .frame(crate::float_card_frame(22))
                        .width(232.0)
                        .show(|ui| {
                            let before = settings.media_filter;
                            crate::left_panel_settings::panel(ui, &mut settings.media_filter);
                            if settings.media_filter != before {
                                changed = true;
                            }
                        });

                    // Search field fills the remaining pill width.
                    let resp = ui.add(
                        crate::emoji::TextEdit::singleline(search)
                            .hint_text(egui::RichText::new("Search tag…").color(MUTED()))
                            .frame(egui::Frame::NONE)
                            .desired_width(ui.available_width())
                            .margin(Margin::symmetric(4, 4)),
                    );
                    if resp.changed() {
                        changed = true;
                    }
                });
            });
        });

    if let Some(resp) = resp {
        ctx.data_mut(|d| d.insert_temp(size_id, resp.response.rect.size()));
        // While the pill is being dragged egui moves the window itself; record
        // the landing spot as a new corner offset so the next frame's
        // `current_pos` (and future resizes/restarts) keep it there relative to
        // the corner.
        if resp.response.dragged() {
            let new_off = (screen.max - resp.response.rect.max).clamp(egui::Vec2::ZERO, max_off);
            ctx.data_mut(|d| d.insert_persisted(off_id, new_off));
        }
    }

    changed
}

/// Aspect ratio (h/w) of an image's thumbnail, or a square default if unknown.
fn aspect_of(thumbs: &ImageCache, video_thumbs: &crate::video::VideoThumbs, path: &Path) -> f32 {
    if crate::is_video(path) {
        video_thumbs.aspect(path)
    } else {
        thumbs.aspect(path)
    }
    .unwrap_or(DEFAULT_ASPECT)
}

/// Index of the shortest column so far.
fn shortest(heights: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..heights.len() {
        if heights[i] < heights[best] {
            best = i;
        }
    }
    best
}

/// Paint one image tile (thumbnail, video poster, or a placeholder) into `rect`.
fn tile(ui: &mut egui::Ui, drawn: &mut Drawn, path: &Path, rect: egui::Rect, selected: bool, is_fav: bool) {
    let radius = CornerRadius::same(CORNER);
    if crate::is_video(path) {
        // A live preview frame (the "Video thumbnail play" setting) wins over the
        // static poster when one is playing for this tile. The poster is still
        // requested every frame: it feeds the tile's aspect ratio, and skipping
        // it while a preview plays would leave finished captures unabsorbed —
        // tiles then sit at the square placeholder size until scrolled back in.
        let poster = drawn.video_thumbs.request(path, ui.ctx());
        match drawn.video_previews.frame(path, ui.ctx()).or(poster) {
            Some(tex) => {
                egui::Image::from_texture(&tex).corner_radius(radius).paint_at(ui, rect);
            }
            None => {
                ui.painter().rect_filled(rect, radius, FIELD());
                let s = (rect.width().min(rect.height()) * 0.35).clamp(24.0, 64.0);
                let icon = egui::Rect::from_center_size(rect.center(), egui::vec2(s, s));
                egui::Image::new(egui::include_image!("../icons/video.svg"))
                    .tint(MUTED())
                    .paint_at(ui, icon);
            }
        }
        // A "video" badge in the top-left corner, matching the left browser.
        crate::left_browser::video_badge(ui, rect);
    } else {
        let now = ui.input(|i| i.time);
        match drawn.thumbs.request(path, now) {
            Cached::Ready(tex) | Cached::Animated(tex) => {
                egui::Image::from_texture(&tex).corner_radius(radius).paint_at(ui, rect);
            }
            Cached::Loading => {
                ui.painter().rect_filled(rect, radius, FIELD());
                let sp = egui::Rect::from_center_size(rect.center(), egui::vec2(26.0, 26.0));
                egui::Spinner::new().color(MUTED()).paint_at(ui, sp);
            }
            Cached::Failed => {
                ui.painter().rect_filled(rect, radius, FIELD());
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Failed",
                    egui::FontId::proportional(12.0),
                    MUTED(),
                );
            }
        }
        // A "GIF" badge marks animated files, matching the left browser.
        if crate::left_browser::is_gif(path) {
            crate::left_browser::gif_badge(ui, rect);
        }
    }
    // A heart in the top-right corner marks favorited files.
    if is_fav {
        heart_badge(ui, rect);
    }

    if selected {
        ui.painter().rect_stroke(
            rect,
            radius,
            // Same weight + colour rules as the browser tiles (accent blue,
            // Aurora pink).
            Stroke::new(3.0_f32, crate::theme::selection_outline()),
            egui::StrokeKind::Inside,
        );
    }
}

/// Draw the favorite heart in a tile's top-right corner (the heart SVG's own pink,
/// no backdrop), with a gentle heartbeat pulse — matching the browser tiles.
fn heart_badge(ui: &egui::Ui, rect: egui::Rect) {
    let base = (rect.width().min(rect.height()) * 0.12).clamp(16.0, 26.0);
    let center = egui::pos2(rect.max.x - base, rect.min.y + base);

    // t in [0,1) over 2s; scale eases 1.0↔1.2 smoothly.
    let t = (ui.input(|i| i.time) % 2.0) / 2.0;
    let scale = 1.0 + 0.1 * (1.0 - (t * std::f64::consts::TAU).cos()) as f32;
    let size = base * scale;

    let badge = egui::Rect::from_center_size(center, egui::vec2(size, size));
    // Rasterize once + GPU-scale (see `left_browser::paint_pulsing_heart`) instead
    // of re-rasterizing the SVG every frame as the pulse size changes.
    let icon = egui::include_image!("../icons/heart.svg");
    crate::left_browser::paint_pulsing_heart(ui, icon, badge, base);
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::similar::{Place, Similar};
    use crate::slider::rig::Rig;

    struct Page {
        fonts: bool,
        similar: Similar,
        selected: Option<PathBuf>,
        thumbs: ImageCache,
        viewer: ImageCache,
        video_thumbs: crate::video::VideoThumbs,
        video_previews: crate::video::VideoPreviews,
        favorites: crate::favorites::Favorites,
        clicked: Option<PathBuf>,
        back: bool,
    }

    fn scene(ui: &mut egui::Ui, s: &mut Page) {
        if !s.fonts {
            return;
        }
        s.thumbs.begin_frame(ui.ctx());
        s.viewer.begin_frame(ui.ctx());
        let drawn = Drawn {
            thumbs: &mut s.thumbs,
            video_thumbs: &mut s.video_thumbs,
            video_previews: &mut s.video_previews,
            favorites: &mut s.favorites,
        };
        let done = show_similar(ui, &mut s.similar, drawn, &mut s.viewer, s.selected.as_deref(), 200.0);
        s.clicked = done.clicked.or(s.clicked.take());
        s.back |= done.back;
    }

    /// Where the pictures are on screen, in the order they're drawn.
    fn pictures(rig: &Rig<Page>) -> Vec<egui::Rect> {
        let picture = |c: &egui::epaint::ClippedShape| match &c.shape {
            // (Not the header's icons.)
            egui::Shape::Rect(r) if r.brush.is_some() && r.rect.height() > 60.0 => Some(r.rect),
            _ => None,
        };
        rig.shapes.iter().filter_map(picture).collect()
    }

    /// Similar images in the gallery: the one they're like in the middle on
    /// top, a line, then the others as tiles, the most alike first. A click on
    /// one opens it, and Back is there however far down it's scrolled.
    #[test]
    fn similar_images_are_under_the_one_they_are_like() {
        let dir = std::env::temp_dir().join(format!("clarity_gallery_similar_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let paths: Vec<PathBuf> = (0..14).map(|i| dir.join(format!("{i:02}.png"))).collect();
        for (i, p) in paths.iter().enumerate() {
            let (w, h) = if i % 3 == 0 { (60, 80) } else { (60, 60) };
            image::RgbImage::from_pixel(w, h, image::Rgb([i as u8 * 9, 90, 90])).save(p).unwrap();
        }
        let found: Vec<(&PathBuf, f32)> =
            paths[1..].iter().enumerate().map(|(i, p)| (p, 0.98 - i as f32 / 100.0)).collect();
        let page = Page {
            fonts: false,
            similar: Similar::stand_in(&paths[0], &found, Place { folder: None, gallery: true }),
            selected: Some(paths[2].clone()),
            thumbs: ImageCache::new(128, 400, false, 2),
            viewer: ImageCache::new(1024, 8, true, 1),
            video_thumbs: crate::video::VideoThumbs::new(),
            video_previews: crate::video::VideoPreviews::new(),
            favorites: crate::favorites::Favorites::load(),
            clicked: None,
            back: false,
        };
        let mut rig = Rig::new(page, scene);
        crate::install_fallback_fonts(&rig.ctx);
        rig.state.fonts = true;
        rig.screen = egui::vec2(700.0, 800.0);
        let wait = |rig: &mut Rig<Page>| {
            for _ in 0..60 {
                std::thread::sleep(std::time::Duration::from_millis(8));
                rig.frame(vec![]);
            }
            rig.idle();
        };
        wait(&mut rig);

        assert_eq!(rig.texts("Similar images").len(), 1);
        assert_eq!(rig.texts("13 found, most alike first").len(), 1);
        let seen = pictures(&rig);
        let (top, tiles) = seen.split_first().unwrap();
        assert!((top.center().x - 350.0).abs() < 7.0, "in the middle: {top:?}");
        assert!((top.height() / top.width() - 80.0 / 60.0).abs() < 0.02 && top.height() > 300.0, "whole: {top:?}");
        // Three to a row, all below it, with the line between.
        let line = rig.shapes.iter().find_map(|c| match &c.shape {
            egui::Shape::LineSegment { points, .. } if points[1].x - points[0].x > 600.0 => Some(points[0].y),
            _ => None,
        });
        let line = line.expect("a line");
        assert!(top.bottom() < line && tiles.iter().all(|t| t.top() > line && t.width() < 230.0), "{line} {seen:?}");
        let mut first: Vec<_> = tiles.iter().filter(|t| (t.top() - tiles[0].top()).abs() < 1.0).collect();
        first.sort_by(|a, b| a.left().total_cmp(&b.left()));
        assert_eq!(first.len(), 3);

        // The first row holds the three most alike, from the left. (There
        // first: moving while pressing would drag the page along.)
        let click = |rig: &mut Rig<Page>, at: egui::Pos2| {
            rig.frame(vec![egui::Event::PointerMoved(at)]);
            rig.click(at);
        };
        for (n, tile) in first.iter().enumerate() {
            click(&mut rig, tile.center());
            assert_eq!(rig.state.clicked.take().as_ref(), Some(&paths[n + 1]));
            rig.idle();
        }
        click(&mut rig, top.center());
        assert_eq!(rig.state.clicked.take().as_ref(), Some(&paths[0]));
        // The selected one has the ring.
        let ring = rig.shapes.iter().find_map(|c| match &c.shape {
            egui::Shape::Rect(r) if r.stroke.width == 3.0 => Some(r.rect),
            _ => None,
        });
        assert!((ring.expect("a ring").center() - first[1].center()).length() < 1.0, "{ring:?}");

        for _ in 0..30 {
            rig.frame(vec![
                egui::Event::PointerMoved(egui::pos2(350.0, 500.0)),
                egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: egui::vec2(0.0, -200.0),
                    phase: egui::TouchPhase::Move,
                    modifiers: egui::Modifiers::NONE,
                },
            ]);
        }
        wait(&mut rig);
        let last = pictures(&rig).iter().map(|r| r.bottom()).fold(0.0, f32::max);
        assert!(last < 800.0 && last > 700.0, "the end of the list is in reach: {last}");
        click(&mut rig, egui::pos2(12.0 + 16.0, 4.0 + 16.0));
        assert!(rig.state.back && rig.state.clicked.is_none());

        // With nothing found it says so.
        rig.state.similar = Similar::stand_in(&paths[0], &[], Place { folder: None, gallery: true });
        wait(&mut rig);
        assert_eq!(pictures(&rig).len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
