//! The left browser panel — a search/filter bar above a scrollable thumbnail
//! list. Ported from terminus2's `LeftBrowserPanel`, without the right details
//! panel.
//!
//! Thumbnails mirror the Java look: each tile is just the image itself (no card
//! box, no filename), scaled to fit a target box while keeping its aspect ratio,
//! centred, with smooth rounded corners and a selection outline. Because tiles
//! have varying heights, the list is virtualized by hand via
//! [`egui::ScrollArea::show_viewport`]: only tiles near the viewport are laid
//! out, drawn, and have their thumbnails decoded — that's the lazy loading.

use std::path::{Path, PathBuf};

use eframe::egui;
use egui::{CornerRadius, Margin, Stroke};

use crate::image_cache::{Cached, ImageCache};
use crate::theme::*;
use crate::{card_frame, svg_button}; // Note: file_name removed from imports

/// Vertical gap between tiles.
const ROW_GAP: f32 = 12.0;
/// Rounded-corner radius of the image (and selection outline).
const CORNER: u8 = 12;
/// Pixels of look-ahead above/below the viewport to decode tiles early.
const PREFETCH_PX: f32 = 600.0;
/// How long the list stays after a newly selected image.
const FOLLOW_SECS: f64 = 1.5;
/// Aspect ratio (h/w) assumed for a tile whose image hasn't decoded yet.
const DEFAULT_ASPECT: f32 = 1.0;

/// What a thumbnail's right-click menu asked the app to do, with the target's
/// index into `images`. Handled by the main app, which owns the list and the
/// delete confirmation flow.
pub enum TileAction {
    None,
    /// Delete this image (and its sidecar), confirming first per the setting.
    Delete(usize),
    /// Move this image (and its sidecar) to the Output folder.
    Move(usize),
    /// Send this image (and its sidecar) to the Link device with this key.
    Send(usize, String),
}

/// Render the left browser panel. `keep_place`: the list changed in place
/// this frame (Live file updates) — the view stays where it is.
///
/// Returns whether the search query changed this frame (so the main app knows
/// to re-filter the list) and any action a tile's right-click menu requested.
#[allow(clippy::too_many_arguments)]
pub fn show(
    ui: &mut egui::Ui,
    images: &[PathBuf],
    filtered: &[usize], // NEW: Pass the cached list in
    search: &mut String,
    selected: &mut Option<usize>,
    thumbs: &mut ImageCache,
    video_thumbs: &mut crate::video::VideoThumbs,
    video_previews: &mut crate::video::VideoPreviews,
    favorites: &mut crate::favorites::Favorites,
    thumb_max_h: f32,
    media_filter: &mut crate::left_panel_settings::MediaFilter,
    keep_place: bool,
) -> (bool, TileAction) {
    let mut search_changed = false;
    let mut action = TileAction::None;

    egui::Panel::left("browser")
        .resizable(false)
        .exact_size(290.0)
        .show_separator_line(false)
        // Trim the top margin so the card rises up close to the top bar,
        // matching the right details panel.
        .frame(egui::Frame::new().fill(BG()).inner_margin(Margin { left: 10, right: 10, top: 0, bottom: 10 }))
        .show_inside(ui, |ui| {
            card_frame(22).show(ui, |ui| {
                // Always fill the full panel height, even with no/few images — otherwise
                // the card shrinks to its content and looks tiny when the list is empty.
                ui.set_min_height(ui.available_height());

                // Top of the card's content; the Filter Settings popup is anchored to
                // this (minus the card's 12px inner margin) so it lines up with the
                // panel's top edge rather than dropping from the lower gear row.
                let card_top = ui.min_rect().top() - 12.0;

                // --- Filter bar: search fills the row, gear embedded inside ---
                // Same darker PANEL + faint-edge box style as the rest of the app.
                let search_frame = egui::Frame::default()
                    .fill(PANEL())
                    .stroke(egui::Stroke::new(1.0_f32, EDGE()))
                    // Half the bar's height (a 32-tall row, 3 of margin and the
                    // outline on each side): fully round ends.
                    .corner_radius(CornerRadius::same(20))
                    .inner_margin(Margin::symmetric(12, 3));

                let mut gear_resp = None;
                search_frame.show(ui, |ui| {
                    // 1. WRAP in horizontal to restrict the height to a single line!
                    ui.horizontal(|ui| {
                        // 2. Lay out from right-to-left inside that single line
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {

                            // Draw the button on the far right — opens Filter Settings.
                            let settings_svg = egui::include_image!("../icons/settings.svg");
                            gear_resp = Some(svg_button(ui, settings_svg, "Filter Settings", 20.0, MUTED()));

                            // The text field consumes exactly the remaining space to the left
                            let resp = ui.add(
                                crate::emoji::TextEdit::singleline(search)
                                    .hint_text("Search tag…")
                                    .frame(egui::Frame::NONE)
                                    .margin(Margin::same(0))
                                    .desired_width(f32::INFINITY),
                            );

                            // NEW: Notify the main loop if the user typed something
                            if resp.changed() {
                                search_changed = true;
                            }
                        });
                    });
                });

                // Filter Settings: a floating popup anchored to the gear (a port of
                // the Java SettingsLeftPanel). `from_toggle_button_response` opens/
                // closes it on each gear click; it also dismisses on a click outside.
                // `RIGHT_START` opens it to the right of the gear so it sits next to
                // the left browser rather than dropping down over the thumbnail list.
                // The app's card frame gives it the same rounded (22px) panel look.
                if let Some(gear) = gear_resp {
                    // Anchor to a rect at the gear's right edge but lifted to the
                    // panel's top, so the popup opens level with the left browser.
                    let gr = gear.rect;
                    let anchor = egui::Rect::from_min_max(
                        egui::pos2(gr.left(), card_top),
                        egui::pos2(gr.right(), card_top),
                    );
                    egui::Popup::from_toggle_button_response(&gear)
                        .anchor(anchor)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .align(egui::RectAlign::RIGHT_START)
                        // Push it clear of the gear/panel edge so it sits in the
                        // gutter beside the left browser rather than overlapping it.
                        .gap(34.0)
                        .frame(crate::float_card_frame(22))
                        .width(232.0)
                        .show(|ui| {
                            crate::left_panel_settings::panel(ui, media_filter);
                        });
                }

                ui.add_space(6.0);

                if filtered.is_empty() {
                    ui.add_space(20.0);
                    ui.vertical_centered(|ui| {
                        let msg = if images.is_empty() {
                            "No images yet"
                        } else {
                            "No matches"
                        };
                        ui.label(egui::RichText::new(msg).color(MUTED()).size(13.0));
                    });
                    return;
                }

                action = thumbnail_list(
                    ui,
                    images,
                    filtered,
                    selected,
                    thumbs,
                    video_thumbs,
                    video_previews,
                    favorites,
                    thumb_max_h,
                    keep_place,
                );
            });
        });

    (search_changed, action)
}

/// The scrollable, hand-virtualized column of bare-image tiles. Returns any
/// action a tile's right-click menu requested.
#[allow(clippy::too_many_arguments)]
fn thumbnail_list(
    ui: &mut egui::Ui,
    images: &[PathBuf],
    filtered: &[usize],
    selected: &mut Option<usize>,
    thumbs: &mut ImageCache,
    video_thumbs: &mut crate::video::VideoThumbs,
    video_previews: &mut crate::video::VideoPreviews,
    favorites: &mut crate::favorites::Favorites,
    thumb_max_h: f32,
    keep_place: bool,
) -> TileAction {
    let mut action = TileAction::None;
    // When the displayed set changes (a new folder is loaded, or the filter
    // changes) snap the scroll back to the top, instead of keeping the stale
    // offset egui persists from the previous list — unless it changed in
    // place (`keep_place`: files joined or left the same folder).
    let signature = list_signature(images, filtered);
    let sig_id = ui.id().with("thumb_list_signature");
    let list_changed = ui.memory_mut(|m| {
        let prev = m.data.get_temp::<u64>(sig_id);
        m.data.insert_temp(sig_id, signature);
        prev != Some(signature)
    });

    // Track the selected *image* (by path, not index) so we keep it in view when
    // the user navigates. Tracking by path also means deleting an image — which
    // keeps the same index but shifts the next image into it — counts as a
    // selection change, so the list follows it instead of snapping to the top.
    let selected_path = (*selected).and_then(|i| images.get(i).cloned());
    let sel_id = ui.id().with("thumb_selected_path");
    let selection_changed = ui.memory_mut(|m| {
        let prev: Option<Option<PathBuf>> = m.data.get_temp(sel_id);
        m.data.insert_temp(sel_id, selected_path.clone());
        prev != Some(selected_path.clone())
    });

    // The list goes to a newly selected image, and stays after it for a
    // moment: on the way to a far one, tiles load and change height, which
    // moves where it is. A scroll by the user ends that.
    let follow_id = ui.id().with("thumb_follow_until");
    let now = ui.input(|i| i.time);
    if selection_changed {
        ui.data_mut(|d| d.insert_temp(follow_id, now + FOLLOW_SECS));
    } else if ui.rect_contains_pointer(ui.max_rect())
        && ui.input(|i| i.smooth_scroll_delta().y != 0.0 || i.pointer.any_down())
    {
        ui.data_mut(|d| d.remove_temp::<f64>(follow_id));
    }
    let following = ui.data(|d| d.get_temp::<f64>(follow_id)).is_some_and(|until| now < until);

    let mut scroll_area = egui::ScrollArea::vertical().auto_shrink([false, false]);
    // A list change snaps to the top — but if the selection also changed (e.g. a
    // new folder selects its first image) let the scroll-to-selected below win.
    if list_changed && !selection_changed && !keep_place {
        scroll_area = scroll_area.vertical_scroll_offset(0.0);
    }

    // The card's inner margin sits between the tiles and the panel edge. Widen
    // the scroll area into that margin so the floating scrollbar rides the
    // card's edge instead of overlapping the images; the tiles are still laid
    // out against the original (narrower) width below.
    const SCROLL_GUTTER: f32 = 12.0;
    let mut scroll_ui = crate::edge_scroll_ui(ui, SCROLL_GUTTER);
    let ui = &mut scroll_ui;

    // Size every tile up front (cheap arithmetic) so we know the total
    // content height and each tile's vertical offset — before showing the
    // scroll area, so the scroll anchor below can correct this frame.
    let avail_w = ui.available_width() - SCROLL_GUTTER;
    let mut sizes: Vec<(f32, f32)> = Vec::with_capacity(filtered.len());
    let mut offsets: Vec<f32> = Vec::with_capacity(filtered.len());
    let mut acc = 0.0;
    for &i in filtered {
        // Videos carry their aspect in the video-thumb cache (known once
        // the poster decodes); images carry it in the image cache. Until
        // either resolves we fall back to a square, then reflow.
        let aspect = if crate::is_video(&images[i]) {
            video_thumbs.aspect(&images[i]).unwrap_or(DEFAULT_ASPECT)
        } else {
            thumbs.aspect(&images[i]).unwrap_or(DEFAULT_ASPECT)
        };
        let size = fit(avail_w, thumb_max_h, aspect);
        offsets.push(acc);
        sizes.push(size);
        acc += size.1 + ROW_GAP;
    }
    let total = (acc - ROW_GAP).max(0.0);

    // Scroll anchoring: tiles above the view that finish decoding change
    // height (square placeholder → real shape) and used to shove the list
    // around while scrolling up, and Live file updates add and remove tiles.
    // Remember a tile on screen — the selected one while it's in view (new
    // tiles mustn't push it away), else the top one — by file (its place in
    // the list can change), and its offset; when its offset moves, move the
    // scroll position with it, so what's on screen stays put.
    let anchor_id = ui.id().with("thumb_scroll_anchor");
    let prev_anchor: Option<Anchor> = ui.data(|d| d.get_temp(anchor_id));
    if (!list_changed || keep_place)
        && !following
        && let Some(anchor) = prev_anchor
        && let Some(row) = anchor.row_in(images, filtered)
        && (offsets[row] - anchor.offset).abs() > 0.5
    {
        scroll_area = scroll_area.vertical_scroll_offset((anchor.scroll + offsets[row] - anchor.offset).max(0.0));
    }

    scroll_area
        .show_viewport(ui, |ui, viewport| {
            // The selected tile if it's in view, else the top visible tile →
            // next frame's scroll anchor.
            let in_view = |r: usize| offsets[r] + sizes[r].1 > viewport.min.y && offsets[r] < viewport.max.y;
            let selected_row = (*selected).and_then(|s| filtered.iter().position(|&i| i == s)).filter(|&r| in_view(r));
            if let Some(row) = selected_row.or_else(|| (0..filtered.len()).find(|&r| in_view(r))) {
                let anchor = Anchor {
                    path: images[filtered[row]].clone(),
                    row,
                    offset: offsets[row],
                    scroll: viewport.min.y,
                };
                ui.data_mut(|d| d.insert_temp(anchor_id, anchor));
            }
            ui.set_min_height(total); // reserve the full scroll range

            let top = ui.min_rect().top();
            let left = ui.min_rect().left();
            let visible_min = viewport.min.y - PREFETCH_PX;
            let visible_max = viewport.max.y + PREFETCH_PX;

            // After a new selection, scroll just enough to have its tile
            // within the viewport.
            if following
                && let Some(sel) = *selected
                    && let Some(row) = filtered.iter().position(|&i| i == sel) {
                        let (tw, th) = sizes[row];
                        let rect = egui::Rect::from_min_size(
                            egui::pos2(left + (avail_w - tw) * 0.5, top + offsets[row]),
                            egui::vec2(tw, th),
                        );
                        ui.scroll_to_rect(rect, None);
                    }

            for (row, &i) in filtered.iter().enumerate() {
                let y = offsets[row];
                let (tw, th) = sizes[row];
                if y + th < visible_min || y > visible_max {
                    continue; // off-screen: don't lay out, draw, or decode it
                }

                // Centre the tile horizontally and place it at its scroll offset.
                let rect = egui::Rect::from_min_size(
                    egui::pos2(left + (avail_w - tw) * 0.5, top + y),
                    egui::vec2(tw, th),
                );

                // Keyed by file, not list position: if the list shifts while a
                // tile's right-click menu is open (a crop or background removal
                // inserts its result), the menu must stay with the file it was
                // opened on, not act on whatever now sits at that position.
                let id = ui.id().with(("thumb", &images[i]));

                // Sense both buttons: left-click selects, right-click opens the
                // tile menu below.
                let resp = ui.interact(rect, id, egui::Sense::click());

                let is_favorite = favorites.is_favorite(&images[i]);
                draw_tile(ui, thumbs, video_thumbs, video_previews, &images[i], rect, *selected == Some(i), is_favorite);
                if let Some(liked) = favorites.ai_opinion(&images[i]) {
                    ai_badge(ui, rect, liked);
                }

                if resp.clicked() {
                    *selected = Some(i);
                }

                tile_menu(&resp, &images[i], i, is_favorite, favorites, &mut action);
            }
        });
    action
}

/// A tile's right-click menu (here and in the Gallery): act on THAT tile
/// (`path`, the `i`th of the list) without having to select it first —
/// favorite, send over Link, move to output, delete. Same look as the
/// viewer's menu, trimmed to list-keeping actions. What it asks of the app is
/// left in `action`.
pub(crate) fn tile_menu(
    resp: &egui::Response,
    path: &Path,
    i: usize,
    is_favorite: bool,
    favorites: &mut crate::favorites::Favorites,
    action: &mut TileAction,
) {
    use crate::zoom::{menu_frame, menu_item, menu_item_danger, menu_sep};
    egui::Popup::context_menu(resp).frame(menu_frame()).show(|ui| {
        ui.spacing_mut().item_spacing.y = 1.0;
        let (fav_icon, fav_label) = if is_favorite {
            (egui::include_image!("../icons/heart_minus.svg"), "Remove Favorite")
        } else {
            (egui::include_image!("../icons/heart_plus.svg"), "Favorite")
        };
        if menu_item(ui, fav_icon, fav_label) {
            favorites.toggle(path);
            ui.close();
        }
        // Link: send it to the other PC.
        for (key, name) in crate::link::send_targets_now() {
            if menu_item(ui, egui::include_image!("../icons/send.svg"), &format!("Send to {name}")) {
                *action = TileAction::Send(i, key);
                ui.close();
            }
        }
        // Zip entries are view-only — nothing ever moves out of or is deleted
        // from an archive, so those rows don't appear.
        if !crate::archive::is_entry(path) {
            menu_sep(ui);
            if menu_item(ui, egui::include_image!("../icons/folderup.svg"), "Move to Output") {
                *action = TileAction::Move(i);
                ui.close();
            }
            if menu_item_danger(ui, egui::include_image!("../icons/delete.svg"), "Delete") {
                *action = TileAction::Delete(i);
                ui.close();
            }
        }
    });
}

impl TileAction {
    /// The same for the image at `to(i)`: this one names it by its place in
    /// another list. Nothing if it isn't there any more.
    pub fn moved(self, to: impl Fn(usize) -> Option<usize>) -> TileAction {
        match self {
            TileAction::None => None,
            TileAction::Delete(i) => to(i).map(TileAction::Delete),
            TileAction::Move(i) => to(i).map(TileAction::Move),
            TileAction::Send(i, key) => to(i).map(|i| TileAction::Send(i, key)),
        }
        .unwrap_or(TileAction::None)
    }
}

/// The browser's scroll anchor: a tile on screen (the selected one, else the
/// top one), where it was in the list, its offset in the list and the scroll
/// position then.
#[derive(Clone)]
struct Anchor {
    path: PathBuf,
    row: usize,
    offset: f32,
    scroll: f32,
}

impl Anchor {
    /// The tile's row in the list now: where it was, unless the list changed
    /// around it — then wherever it went (`None` once it's gone).
    fn row_in(&self, images: &[PathBuf], filtered: &[usize]) -> Option<usize> {
        let at = |r: usize| filtered.get(r).is_some_and(|&i| images[i] == self.path);
        if at(self.row) { Some(self.row) } else { (0..filtered.len()).find(|&r| at(r)) }
    }
}

/// A cheap fingerprint of the currently displayed list. Changes when a new
/// folder is loaded or the filter changes, which is our cue to reset the
/// scroll position to the top.
fn list_signature(images: &[PathBuf], filtered: &[usize]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    images.len().hash(&mut h);
    images.first().hash(&mut h);
    images.last().hash(&mut h);
    filtered.len().hash(&mut h);
    filtered.first().hash(&mut h);
    filtered.last().hash(&mut h);
    h.finish()
}

/// Paint a single bare-image tile (image, or a placeholder while it loads),
/// with rounded corners and a selection outline.
#[allow(clippy::too_many_arguments)] // threads the view's caches/state, not data
fn draw_tile(
    ui: &egui::Ui,
    thumbs: &mut ImageCache,
    video_thumbs: &mut crate::video::VideoThumbs,
    video_previews: &mut crate::video::VideoPreviews,
    path: &Path,
    rect: egui::Rect,
    is_selected: bool,
    is_favorite: bool,
) {
    let radius = CornerRadius::same(CORNER);

    if crate::is_video(path) {
        // Prefer a live preview frame (the "Video thumbnail play" setting); else
        // the decoded poster; else a placeholder tile with a video glyph. The
        // poster is still requested every frame: it feeds the tile's aspect
        // ratio, and skipping it while a preview plays would leave finished
        // captures unabsorbed — tiles then keep the placeholder size until
        // scrolled back in.
        let poster = video_thumbs.request(path, ui.ctx());
        match video_previews.frame(path, ui.ctx()).or(poster) {
            Some(tex) => {
                egui::Image::from_texture(&tex)
                    .corner_radius(radius)
                    .paint_at(ui, rect);
            }
            None => {
                ui.painter().rect_filled(rect, radius, FIELD());
                let s = (rect.width().min(rect.height()) * 0.4).clamp(24.0, 72.0);
                let icon_rect = egui::Rect::from_center_size(rect.center(), egui::vec2(s, s));
                egui::Image::new(egui::include_image!("../icons/video.svg"))
                    .tint(MUTED())
                    .paint_at(ui, icon_rect);
            }
        }
        video_badge(ui, rect);
    } else {
        let now = ui.input(|i| i.time);
        match thumbs.request(path, now) {
            // Thumbnails are still images (this cache doesn't animate), but handle the
            // animated variant too so a frame still draws if that ever changes.
            Cached::Ready(tex) | Cached::Animated(tex) => {
                egui::Image::from_texture(&tex)
                    .corner_radius(radius)
                    .paint_at(ui, rect);
            }
            Cached::Loading => {
                ui.painter().rect_filled(rect, radius, FIELD());
                let spinner = egui::Rect::from_center_size(rect.center(), egui::vec2(28.0, 28.0));
                egui::Spinner::new().color(MUTED()).paint_at(ui, spinner);
            }
            Cached::Failed => {
                ui.painter().rect_filled(rect, radius, FIELD());
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Failed",
                    egui::FontId::proportional(13.0),
                    MUTED(),
                );
            }
        }

        // A small "GIF" badge marks animated files (which play in the centre viewer).
        if is_gif(path) {
            gif_badge(ui, rect);
        }
    }

    // A heart in the top-right corner marks favorited files (right-click toggles).
    if is_favorite {
        heart_badge(ui, rect);
    }

    if is_selected {
        // Accent-blue outline in every theme (light modes use their deeper
        // accent); pink under Aurora to match its warm glow.
        ui.painter().rect_stroke(
            rect,
            radius,
            Stroke::new(3.0_f32, crate::theme::selection_outline()),
            egui::StrokeKind::Inside,
        );
    }
}

/// The work assistant's opinion of an image it was shown (src/assistant.rs),
/// in the tile's bottom-left corner (the top ones have the GIF and video
/// marks and the user's own heart): the AI mark on a small dark pill, with
/// a heart when it liked the image and a struck-out one when it didn't.
pub fn ai_badge(ui: &egui::Ui, rect: egui::Rect, liked: bool) {
    let h = (rect.width().min(rect.height()) * 0.14).clamp(18.0, 24.0);
    let icon = h * 0.62;
    let pill = egui::Rect::from_min_size(rect.left_bottom() + egui::vec2(6.0, -6.0 - h), egui::vec2(h * 0.5 + icon * 2.0 + 4.0, h));
    if !ui.is_rect_visible(pill) {
        return;
    }
    let p = ui.painter();
    p.rect_filled(pill, h / 2.0, egui::Color32::from_black_alpha(170));
    let at = |n: f32| egui::Rect::from_center_size(egui::pos2(pill.left() + h * 0.25 + icon * (n + 0.5) + n * 4.0, pill.center().y), egui::vec2(icon, icon));
    egui::Image::new(egui::include_image!("../icons/AI.svg")).tint(crate::tag_manager::AI_NEW_VIOLET).paint_at(ui, at(0.0));
    if liked {
        // (Its own pink, as the user's heart has.)
        egui::Image::new(egui::include_image!("../icons/heart.svg")).paint_at(ui, at(1.0));
    } else {
        egui::Image::new(egui::include_image!("../icons/heart_minus.svg")).tint(egui::Color32::from_gray(170)).paint_at(ui, at(1.0));
    }
}

/// Draw the favorite heart in the tile's top-right corner (no backdrop — just the
/// heart glyph), with a gentle "heartbeat" pulse, ported from terminus2's
/// `ThumbnailToggleButton`: the glyph scales 1.0→1.2→1.0 over a 2-second cycle.
fn heart_badge(ui: &egui::Ui, rect: egui::Rect) {
    const BASE: f32 = 18.0;
    let center = egui::pos2(rect.max.x - 18.0, rect.min.y + 18.0);

    // t in [0,1) over 2s; scale = 1 + 0.1·(1 − cos(2πt)) eases 1.0↔1.2 smoothly.
    let t = (ui.input(|i| i.time) % 2.0) / 2.0;
    let scale = 1.0 + 0.1 * (1.0 - (t * std::f64::consts::TAU).cos()) as f32;
    let size = BASE * scale;

    let badge = egui::Rect::from_center_size(center, egui::vec2(size, size));
    // No tint — show the heart SVG's own colour (`#FF5FA0`). Tinting multiplies,
    // which would darken the pink toward red.
    let icon = egui::include_image!("../icons/heart.svg");
    paint_pulsing_heart(ui, icon, badge, BASE);

    // Animate at ~30 FPS rather than unbounded — plenty for a gentle pulse, and it
    // stops a single on-screen heart from pegging the whole app's redraw rate.
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));
}

/// Draw a heart SVG into `badge`, rasterizing it ONCE at a fixed size (with a
/// little headroom for the pulse peak) and GPU-scaling that cached texture to the
/// current pulse size. Painting the `Image` directly at the ever-changing pulse
/// size re-rasterizes the SVG every frame, which pegs the CPU when many favorited
/// tiles are visible. Shared by the browser and gallery heart badges.
pub(crate) fn paint_pulsing_heart(
    ui: &egui::Ui,
    icon: egui::ImageSource<'_>,
    badge: egui::Rect,
    base: f32,
) {
    let raster = egui::vec2(base * 1.2, base * 1.2);
    if let Ok(egui::load::TexturePoll::Ready { texture }) =
        egui::Image::new(icon).load_for_size(ui.ctx(), raster)
    {
        let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        ui.painter().image(texture.id, badge, uv, egui::Color32::WHITE);
    }
}

/// True if `path` has a `.gif` extension.
pub(crate) fn is_gif(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gif"))
        .unwrap_or(false)
}

/// Draw a small "GIF" badge (SVG) in the tile's top-left corner, on a dark
/// rounded backdrop so it reads on any image.
pub(crate) fn gif_badge(ui: &egui::Ui, rect: egui::Rect) {
    // Square so the GIF wordmark in the (square) SVG keeps its proportions.
    let badge = egui::Rect::from_min_size(rect.min + egui::vec2(6.0, 6.0), egui::vec2(24.0, 24.0));
    ui.painter()
        .rect_filled(badge, CornerRadius::same(6), egui::Color32::from_black_alpha(150));
    let icon = egui::include_image!("../icons/gif.svg");
    egui::Image::new(icon)
        .tint(egui::Color32::WHITE)
        .paint_at(ui, badge);
}

/// Draw a small "video" badge (SVG) in the tile's top-left corner, on a dark
/// rounded backdrop — same treatment as the GIF badge.
pub(crate) fn video_badge(ui: &egui::Ui, rect: egui::Rect) {
    let badge = egui::Rect::from_min_size(rect.min + egui::vec2(6.0, 6.0), egui::vec2(24.0, 24.0));
    ui.painter()
        .rect_filled(badge, CornerRadius::same(6), egui::Color32::from_black_alpha(150));
    let icon = egui::include_image!("../icons/video.svg");
    egui::Image::new(icon)
        .tint(egui::Color32::WHITE)
        .paint_at(ui, badge.shrink(3.0));
}

/// Scale a `(w=1, h=aspect)` image to fit inside `max_w × max_h`, preserving
/// aspect ratio. Returns the resulting `(width, height)` in points.
fn fit(max_w: f32, max_h: f32, aspect: f32) -> (f32, f32) {
    let h_at_full_width = max_w * aspect;
    if h_at_full_width <= max_h {
        (max_w, h_at_full_width) // limited by width (landscape / square)
    } else {
        (max_h / aspect, max_h) // limited by height (portrait)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slider::rig::Rig;

    struct List {
        images: Vec<PathBuf>,
        selected: Option<usize>,
        thumbs: ImageCache,
        video_thumbs: crate::video::VideoThumbs,
        video_previews: crate::video::VideoPreviews,
        favorites: crate::favorites::Favorites,
    }

    fn scene(ui: &mut egui::Ui, l: &mut List) {
        l.thumbs.begin_frame(ui.ctx());
        let filtered: Vec<usize> = (0..l.images.len()).collect();
        thumbnail_list(
            ui,
            &l.images,
            &filtered,
            &mut l.selected,
            &mut l.thumbs,
            &mut l.video_thumbs,
            &mut l.video_previews,
            &mut l.favorites,
            400.0,
            false,
        );
        l.thumbs.retain_visible();
    }

    /// Where the selected tile is on screen, if it was drawn at all.
    fn ring(rig: &Rig<List>) -> Option<egui::Rect> {
        rig.shapes.iter().find_map(|c| match &c.shape {
            egui::Shape::Rect(r) if r.stroke.width == 3.0 => Some(r.rect),
            _ => None,
        })
    }

    /// Frames for as long as pictures take to load.
    fn wait(rig: &mut Rig<List>) {
        for _ in 0..90 {
            std::thread::sleep(std::time::Duration::from_millis(8));
            rig.frame(vec![]);
        }
    }

    /// Selecting a picture far down the list, as a click on a similar image
    /// does, ends with it in view, though every tile on the way there changes
    /// its height as it loads. After that the list is the user's to scroll.
    #[test]
    fn a_far_selection_comes_into_view() {
        let dir = std::env::temp_dir().join(format!("clarity_left_list_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let images: Vec<PathBuf> = (0..60).map(|i| dir.join(format!("{i:02}.png"))).collect();
        for (i, p) in images.iter().enumerate() {
            let (w, h) = if i % 3 == 0 { (60, 40) } else { (40, 60) };
            image::RgbImage::from_pixel(w, h, image::Rgb([i as u8 * 4, 90, 90])).save(p).unwrap();
        }
        let state = List {
            images,
            selected: Some(0),
            thumbs: ImageCache::new(128, 400, false, 2),
            video_thumbs: crate::video::VideoThumbs::new(),
            video_previews: crate::video::VideoPreviews::new(),
            favorites: crate::favorites::Favorites::load(),
        };
        let mut rig = Rig::new(state, scene);
        rig.screen = egui::vec2(300.0, 800.0);
        wait(&mut rig);
        for to in [44, 7, 59, 0] {
            rig.state.selected = Some(to);
            wait(&mut rig);
            let at = ring(&rig).unwrap_or_else(|| panic!("{to} isn't on screen"));
            assert!(at.top() >= -1.0 && at.bottom() <= 801.0, "{to} is at {at:?}");
        }

        // Scrolled away from, it stays away.
        rig.state.selected = Some(30);
        rig.frame(vec![]);
        for _ in 0..20 {
            rig.frame(vec![
                egui::Event::PointerMoved(egui::pos2(150.0, 400.0)),
                egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: egui::vec2(0.0, -200.0),
                    phase: egui::TouchPhase::Move,
                    modifiers: egui::Modifiers::NONE,
                },
            ]);
        }
        wait(&mut rig);
        assert!(ring(&rig).is_none_or(|at| at.bottom() < 0.0), "{:?}", ring(&rig));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
