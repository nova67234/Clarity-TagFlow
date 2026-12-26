//! The app's text box: egui's, with emoji in colour, each of them handled as
//! the one character it looks like.
//!
//! egui draws text in one colour and lays it out `char` by `char`, and many
//! emoji are several: a flag is two letters, a thumb with a skin tone is a
//! thumb and a swatch, a family is its people and the joiners between them.
//! Left to itself a text box shows the parts, and Backspace takes one of them.
//! So here an emoji is laid out as a gap of one width, whatever it's made of,
//! and its Twemoji picture (as in a sent chat message) is painted in the gap.
//! The text itself is never changed.
//!
//! Every text box in the app is this one: a test below looks for others.

use std::any::TypeId;
use std::ops::Range;
use std::sync::Arc;

use eframe::egui::text::{CCursor, CCursorRange, LayoutJob, LayoutSection, TextFormat};
use eframe::egui::text_edit::TextEditOutput;
use eframe::egui::{self, Align, Color32, FontSelection, Galley, TextBuffer, Ui};
use unicode_segmentation::UnicodeSegmentation;

/// The side of an emoji's picture and the width of its gap, in font sizes.
const SIDE: f32 = 1.15;
const GAP: f32 = 1.25;

type Layouter<'t> = &'t mut dyn FnMut(&Ui, &dyn TextBuffer, f32) -> Arc<Galley>;

/// [`egui::TextEdit`], with emoji. The settings the app uses, under the same
/// names; egui's own defaults for what isn't set.
#[must_use = "Put this widget in a ui with `ui.add(widget)`"]
pub struct TextEdit<'t> {
    text: &'t mut dyn TextBuffer,
    multiline: bool,
    password: bool,
    id: Option<egui::Id>,
    hint: egui::Atoms<'static>,
    font: FontSelection,
    color: Option<Color32>,
    layouter: Option<Layouter<'t>>,
    frame: Option<egui::Frame>,
    margin: Option<egui::Margin>,
    width: Option<f32>,
    rows: Option<usize>,
    align: [Align; 2],
    char_limit: usize,
    return_key: Option<egui::KeyboardShortcut>,
}

impl<'t> TextEdit<'t> {
    pub fn singleline(text: &'t mut dyn TextBuffer) -> Self {
        Self { multiline: false, ..Self::multiline(text) }
    }

    pub fn multiline(text: &'t mut dyn TextBuffer) -> Self {
        Self {
            text,
            multiline: true,
            password: false,
            id: None,
            hint: Default::default(),
            font: FontSelection::default(),
            color: None,
            layouter: None,
            frame: None,
            margin: None,
            width: None,
            rows: None,
            align: [Align::LEFT, Align::TOP],
            char_limit: usize::MAX,
            return_key: None,
        }
    }

    pub fn id(mut self, id: egui::Id) -> Self {
        self.id = Some(id);
        self
    }

    pub fn hint_text(mut self, hint: impl egui::IntoAtoms<'static>) -> Self {
        self.hint = hint.into_atoms();
        self
    }

    /// Show dots for what's typed (emoji too: a password box is egui's own).
    pub fn password(mut self, password: bool) -> Self {
        self.password = password;
        self
    }

    pub fn font(mut self, font: impl Into<FontSelection>) -> Self {
        self.font = font.into();
        self
    }

    pub fn text_color(mut self, color: Color32) -> Self {
        self.color = Some(color);
        self
    }

    pub fn layouter(mut self, layouter: Layouter<'t>) -> Self {
        self.layouter = Some(layouter);
        self
    }

    pub fn frame(mut self, frame: egui::Frame) -> Self {
        self.frame = Some(frame);
        self
    }

    pub fn margin(mut self, margin: impl Into<egui::Margin>) -> Self {
        self.margin = Some(margin.into());
        self
    }

    pub fn desired_width(mut self, width: f32) -> Self {
        self.width = Some(width);
        self
    }

    pub fn desired_rows(mut self, rows: usize) -> Self {
        self.rows = Some(rows);
        self
    }

    pub fn horizontal_align(mut self, align: Align) -> Self {
        self.align[0] = align;
        self
    }

    pub fn vertical_align(mut self, align: Align) -> Self {
        self.align[1] = align;
        self
    }

    pub fn char_limit(mut self, limit: usize) -> Self {
        self.char_limit = limit;
        self
    }

    pub fn return_key(mut self, key: egui::KeyboardShortcut) -> Self {
        self.return_key = Some(key);
        self
    }

    pub fn show(self, ui: &mut Ui) -> TextEditOutput {
        let Self { text, multiline, password, mut layouter, align, .. } = self;
        let font = self.font.resolve(ui.style());
        // (egui's own choice of colour and layout, for what isn't set.)
        let color = self
            .color
            .or(ui.visuals().override_text_color)
            .unwrap_or_else(|| ui.visuals().widgets.inactive.text_color());
        let layout_font = font.clone();
        let mut with_emoji = move |ui: &Ui, text: &dyn TextBuffer, wrap: f32| {
            let plain = match &mut layouter {
                Some(layouter) => layouter(ui, text, wrap),
                None => {
                    let (text, font) = (text.as_str().to_owned(), layout_font.clone());
                    let mut job = if multiline {
                        LayoutJob::simple(text, font, color, wrap)
                    } else {
                        LayoutJob::simple_singleline(text, font, color)
                    };
                    job.halign = align[0];
                    ui.fonts_mut(|f| f.layout_job(job))
                }
            };
            lay_out(ui, plain)
        };

        let mut buffer = WholeEmoji { text, whole: !password };
        let mut edit =
            if multiline { egui::TextEdit::multiline(&mut buffer) } else { egui::TextEdit::singleline(&mut buffer) }
                .hint_text(self.hint)
                .password(password)
                .font(font)
                .text_color(color)
                .horizontal_align(align[0])
                .vertical_align(align[1])
                .char_limit(self.char_limit);
        if !password {
            edit = edit.layouter(&mut with_emoji);
        }
        if let Some(id) = self.id {
            edit = edit.id(id);
        }
        if let Some(frame) = self.frame {
            edit = edit.frame(frame);
        }
        if let Some(margin) = self.margin {
            edit = edit.margin(margin);
        }
        if let Some(width) = self.width {
            edit = edit.desired_width(width);
        }
        if let Some(rows) = self.rows {
            edit = edit.desired_rows(rows);
        }
        if let Some(key) = self.return_key {
            edit = edit.return_key(key);
        }
        let mut out = edit.show(ui);
        if !password {
            let galley = Arc::clone(&out.galley);
            let found = emoji_in(galley.text());
            if !found.is_empty() {
                keep_cursor_out(ui, &mut out, &found);
                paint(ui, &out, &found);
            }
        }
        out
    }
}

impl egui::Widget for TextEdit<'_> {
    fn ui(self, ui: &mut Ui) -> egui::Response {
        self.show(ui).response.response
    }
}

/// An emoji in a text, and where: which of its bytes and which of its chars.
struct Emoji<'t> {
    text: &'t str,
    bytes: Range<usize>,
    chars: Range<usize>,
    svg: &'static [u8],
}

/// The emoji in `text` that are shown in colour, in order.
fn emoji_in(text: &str) -> Vec<Emoji<'_>> {
    let mut found = vec![];
    let mut chars = text.char_indices().enumerate().peekable();
    while let Some((index, (byte, c))) = chars.next() {
        let next = chars.peek().map(|&(_, (_, next))| next);
        if !is_emoji(c) && !next.is_some_and(makes_emoji) {
            continue;
        }
        let Some(whole) = text[byte..].graphemes(true).next().filter(|g| !g.contains('\u{fe0e}')) else { continue };
        // One newer than the pictures is shown as the emoji it's made of.
        let first = &whole[..c.len_utf8()];
        let picture = |piece| super::emoji_svg(piece).map(|svg| (piece, svg));
        let Some((piece, svg)) = picture(whole).or_else(|| picture(first).filter(|_| is_emoji(c))) else { continue };
        let len = piece.chars().count();
        found.push(Emoji { text: piece, bytes: byte..byte + piece.len(), chars: index..index + len, svg });
        for _ in 1..len {
            chars.next();
        }
    }
    found
}

/// Whether `c` is an emoji on its own. (Unicode's Emoji_Presentation below
/// U+1F000, and all the pictographs above. Others, ❤ and ✔ and ™ among them,
/// are text until a U+FE0F says otherwise.)
fn is_emoji(c: char) -> bool {
    matches!(c,
        '\u{1f000}'..='\u{1faff}'
        | '\u{231a}'..='\u{231b}' | '\u{23e9}'..='\u{23ec}' | '\u{23f0}' | '\u{23f3}' | '\u{25fd}'..='\u{25fe}'
        | '\u{2614}'..='\u{2615}' | '\u{2648}'..='\u{2653}' | '\u{267f}' | '\u{2693}' | '\u{26a1}'
        | '\u{26aa}'..='\u{26ab}' | '\u{26bd}'..='\u{26be}' | '\u{26c4}'..='\u{26c5}' | '\u{26ce}' | '\u{26d4}'
        | '\u{26ea}' | '\u{26f2}'..='\u{26f3}' | '\u{26f5}' | '\u{26fa}' | '\u{26fd}' | '\u{2705}'
        | '\u{270a}'..='\u{270b}' | '\u{2728}' | '\u{274c}' | '\u{274e}' | '\u{2753}'..='\u{2755}' | '\u{2757}'
        | '\u{2795}'..='\u{2797}' | '\u{27b0}' | '\u{27bf}' | '\u{2b1b}'..='\u{2b1c}' | '\u{2b50}' | '\u{2b55}')
}

/// Whether `c` can make an emoji of the char before it: the emoji style mark,
/// the joiner, a skin tone.
fn makes_emoji(c: char) -> bool {
    matches!(c, '\u{fe0f}' | '\u{200d}' | '\u{1f3fb}'..='\u{1f3ff}')
}

/// `plain` laid out again with a gap for each of its emoji. Still the same
/// text, char for char.
fn lay_out(ui: &Ui, plain: Arc<Galley>) -> Arc<Galley> {
    let found = emoji_in(plain.text());
    if found.is_empty() {
        return plain;
    }
    let mut spaced = ui.fonts_mut(|fonts| {
        let job = with_gaps(fonts, &plain.job, &found);
        fonts.layout_job(job)
    });
    // The gaps were made with other chars: put the text's own back.
    let galley = Arc::make_mut(&mut spaced);
    galley.job = Arc::clone(&plain.job);
    for (emoji, (row, column)) in found.iter().zip(places(galley, &found)) {
        let row = Arc::make_mut(&mut galley.rows[row].row);
        for (glyph, c) in row.glyphs[column..].iter_mut().zip(emoji.text.chars()) {
            glyph.chr = c;
        }
    }
    spaced
}

/// `job` with every emoji a no-break space as wide as its picture needs, then
/// a joiner (which has no width) for each of its other chars.
fn with_gaps(fonts: &mut egui::epaint::text::FontsView<'_>, job: &LayoutJob, found: &[Emoji<'_>]) -> LayoutJob {
    const SPACE: char = '\u{a0}';
    let mut out = job.clone();
    out.text.clear();
    out.sections.clear();
    let mut push = |text: &str, leading_space: f32, format: TextFormat| {
        let start = out.text.len();
        out.text.push_str(text);
        out.sections.push(LayoutSection { leading_space, byte_range: start..out.text.len(), format });
    };
    let mut found = found.iter().peekable();
    let mut at = 0;
    for section in &job.sections {
        let mut leading = section.leading_space;
        at = section.byte_range.start.max(at);
        while let Some(emoji) = found.next_if(|e| e.bytes.start < section.byte_range.end) {
            if at < emoji.bytes.start {
                push(&job.text[at..emoji.bytes.start], std::mem::take(&mut leading), section.format.clone());
            }
            let mut format = section.format.clone();
            format.line_height = Some(format.line_height.unwrap_or_else(|| fonts.row_height(&format.font_id)));
            let size = format.font_id.size;
            let space = fonts.glyph_width(&format.font_id, SPACE);
            if space > 0.0 {
                format.font_id.size = size * GAP * size / space;
            }
            let gap: String = std::iter::once(SPACE).chain(emoji.chars.clone().skip(1).map(|_| '\u{200d}')).collect();
            push(&gap, std::mem::take(&mut leading), format);
            at = emoji.bytes.end;
        }
        if at < section.byte_range.end {
            push(&job.text[at..section.byte_range.end], leading, section.format.clone());
            at = section.byte_range.end;
        }
    }
    out
}

/// The row each emoji starts on, and its glyph there.
fn places(galley: &Galley, found: &[Emoji<'_>]) -> Vec<(usize, usize)> {
    let mut places = Vec::with_capacity(found.len());
    let mut found = found.iter().peekable();
    let mut first = 0;
    for (index, row) in galley.rows.iter().enumerate() {
        let end = first + row.glyphs.len();
        while let Some(emoji) = found.next_if(|e| e.chars.start < end) {
            places.push((index, emoji.chars.start - first));
        }
        first = end + usize::from(row.ends_with_newline);
    }
    places
}

/// Paint the emoji of a text box just shown into their gaps.
fn paint(ui: &Ui, out: &TextEditOutput, found: &[Emoji<'_>]) {
    let painter = ui.painter_at(out.text_clip_rect.expand(1.0));
    let pixels = ui.pixels_per_point();
    let round = |points: f32| (points * pixels).round() / pixels;
    let origin = out.galley_pos - egui::vec2(out.galley.rect.left(), 0.0);
    for (emoji, (row, column)) in found.iter().zip(places(&out.galley, found)) {
        let row = &out.galley.rows[row];
        let glyph = &row.glyphs[column];
        let side = round(glyph.advance_width * SIDE / GAP);
        let corner = origin
            + row.pos.to_vec2()
            + egui::vec2(glyph.pos.x + (glyph.advance_width - side) / 2.0, (row.size.y - side) / 2.0);
        let rect = egui::Rect::from_min_size(egui::pos2(round(corner.x), round(corner.y)), egui::Vec2::splat(side));
        if !painter.clip_rect().intersects(rect) {
            continue;
        }
        let picture = egui::Image::new(egui::ImageSource::Bytes {
            uri: super::emoji_uri(emoji.text).into(),
            bytes: egui::load::Bytes::Static(emoji.svg),
        });
        match picture.load_for_size(ui.ctx(), rect.size()) {
            Ok(egui::load::TexturePoll::Ready { texture }) => {
                let whole = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                painter.image(texture.id, rect, whole, Color32::WHITE);
            }
            // No picture (yet): the font's outline of it.
            _ => {
                let font = egui::FontId::proportional(glyph.advance_width / GAP);
                let first = emoji.text.chars().next().unwrap_or_default();
                painter.text(rect.center(), egui::Align2::CENTER_CENTER, first, font, ui.visuals().text_color());
            }
        }
    }
}

/// A click or an arrow key can leave the cursor between the chars of an emoji:
/// move it out, on the side it was going to.
fn keep_cursor_out(ui: &Ui, out: &mut TextEditOutput, found: &[Emoji<'_>]) {
    let id = out.response.response.id;
    let Some(range) = out.state.cursor.char_range().filter(|_| ui.memory(|m| m.has_focus(id))) else { return };
    let back = ui.input(|i| i.key_pressed(egui::Key::ArrowLeft));
    let outside = |cursor: CCursor| {
        let inside = found.iter().find(|e| e.chars.start < cursor.index && cursor.index < e.chars.end);
        let index = inside.map_or(cursor.index, |e| if back { e.chars.start } else { e.chars.end });
        CCursor { index, ..cursor }
    };
    let moved = CCursorRange { primary: outside(range.primary), secondary: outside(range.secondary), ..range };
    if moved != range {
        out.state.cursor.set_char_range(Some(moved));
        out.state.clone().store(ui.ctx(), id);
        out.cursor_range = Some(moved);
        ui.ctx().request_repaint();
    }
}

/// A text box's text, where Backspace and Delete take a whole emoji.
struct WholeEmoji<'t> {
    text: &'t mut dyn TextBuffer,
    /// Off for a password, whose dots are a char each.
    whole: bool,
}

impl WholeEmoji<'_> {
    /// The chars to delete for the one at `index`.
    fn unit(&self, index: usize) -> [CCursor; 2] {
        let found = if self.whole { emoji_in(self.text.as_str()) } else { vec![] };
        let chars = found.into_iter().map(|e| e.chars).find(|c| c.contains(&index)).unwrap_or(index..index + 1);
        [CCursor::new(chars.start), CCursor::new(chars.end)]
    }
}

impl TextBuffer for WholeEmoji<'_> {
    fn is_mutable(&self) -> bool {
        self.text.is_mutable()
    }

    fn as_str(&self) -> &str {
        self.text.as_str()
    }

    fn insert_text(&mut self, text: &str, char_index: usize) -> usize {
        self.text.insert_text(text, char_index)
    }

    fn delete_char_range(&mut self, char_range: Range<usize>) {
        self.text.delete_char_range(char_range);
    }

    fn clear(&mut self) {
        self.text.clear();
    }

    fn replace_with(&mut self, text: &str) {
        self.text.replace_with(text);
    }

    fn take(&mut self) -> String {
        self.text.take()
    }

    fn delete_previous_char(&mut self, cursor: CCursor) -> CCursor {
        if cursor.index == 0 {
            return cursor;
        }
        let unit = self.unit(cursor.index - 1);
        self.delete_selected_ccursor_range(unit)
    }

    fn delete_next_char(&mut self, cursor: CCursor) -> CCursor {
        let unit = self.unit(cursor.index);
        self.delete_selected_ccursor_range(unit)
    }

    fn type_id(&self) -> TypeId {
        TypeId::of::<WholeEmoji<'static>>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slider::rig::Rig;
    use eframe::egui::{Event, Key};

    /// Several chars each: a family, a skin tone, a flag, a style mark, a
    /// keycap and a flag spelled in tags.
    const LONG: [&str; 6] = [
        "👨\u{200d}👩\u{200d}👧",
        "👍🏽",
        "🇯🇵",
        "❤\u{fe0f}",
        "1\u{fe0f}\u{20e3}",
        "🏴\u{e0067}\u{e0062}\u{e0065}\u{e006e}\u{e0067}\u{e007f}",
    ];

    struct Box1 {
        text: String,
        password: bool,
        multiline: bool,
        /// The cursor, and where the text landed.
        cursor: Option<usize>,
        galley: Option<(Arc<Galley>, egui::Pos2)>,
    }

    fn scene(ui: &mut Ui, s: &mut Box1) {
        let edit = if s.multiline { TextEdit::multiline(&mut s.text) } else { TextEdit::singleline(&mut s.text) };
        let out = edit.password(s.password).font(egui::FontId::proportional(14.0)).desired_width(300.0).show(ui);
        s.cursor = out.cursor_range.map(|r| r.primary.index);
        s.galley = Some((Arc::clone(&out.galley), out.galley_pos));
    }

    /// The box with `text` in it and the cursor at its end.
    fn typed(text: &str, password: bool, multiline: bool) -> Rig<Box1> {
        let mut rig = Rig::new(Box1 { text: String::new(), password, multiline, cursor: None, galley: None }, scene);
        egui_extras::install_image_loaders(&rig.ctx);
        rig.click(egui::pos2(30.0, 16.0));
        rig.idle();
        rig.type_text(text);
        rig.idle();
        assert_eq!(rig.state.text, text);
        rig
    }

    fn chars(text: &str) -> usize {
        text.chars().count()
    }

    /// The pictures the last frame painted.
    fn pictures(rig: &Rig<Box1>) -> Vec<egui::Rect> {
        fn find(shape: &egui::Shape, found: &mut Vec<egui::Rect>) {
            match shape {
                egui::Shape::Rect(r) if r.brush.is_some() => found.push(r.rect),
                egui::Shape::Mesh(m) if m.texture_id != egui::TextureId::default() => found.push(m.calc_bounds()),
                egui::Shape::Vec(shapes) => shapes.iter().for_each(|s| find(s, found)),
                _ => {}
            }
        }
        let mut found = vec![];
        rig.shapes.iter().for_each(|c| find(&c.shape, &mut found));
        found
    }

    #[test]
    fn emoji_are_found_whole_and_symbols_stay_text() {
        let text = format!("a😀b{}c ❤ ✔ ™ © 1 # é 日本 😀\u{fe0e}", LONG.concat());
        let found: Vec<&str> = emoji_in(&text).iter().map(|e| e.text).collect();
        let mut expected = vec!["😀"];
        expected.extend(LONG);
        assert_eq!(found, expected);
        for e in emoji_in(&text) {
            assert_eq!(&text[e.bytes.clone()], e.text);
            assert_eq!(text.chars().skip(e.chars.start).take(e.chars.len()).collect::<String>(), e.text);
        }
        // Two people joined in a way there's no picture of: one of each.
        let found: Vec<&str> = emoji_in("👽\u{200d}🎃").iter().map(|e| e.text).collect();
        assert_eq!(found, ["👽", "🎃"]);
    }

    #[test]
    fn each_emoji_is_one_picture_of_one_size_in_the_text() {
        let mut widths = vec![];
        for emoji in ["😀"].into_iter().chain(LONG) {
            let rig = typed(&format!("a{emoji}b"), false, false);
            let (galley, pos) = rig.state.galley.clone().unwrap();
            assert_eq!(galley.text(), rig.state.text, "the text itself is unchanged");
            let shown: String = galley.rows[0].glyphs.iter().map(|g| g.chr).collect();
            assert_eq!(shown, rig.state.text);
            let edge = |index| pos.x + galley.pos_from_cursor(CCursor::new(index)).left();
            let (left, right) = (edge(1), edge(1 + chars(emoji)));
            widths.push(right - left);
            let pictures = pictures(&rig);
            assert_eq!(pictures.len(), 1, "{emoji:?}");
            assert!(pictures[0].left() >= left - 1.0 && pictures[0].right() <= right + 1.0, "{emoji:?} is in its gap");
            // The row is no taller for it.
            let plain = typed("ab", false, false).state.galley.unwrap().0;
            assert_eq!(galley.rows[0].size.y, plain.rows[0].size.y);
        }
        assert!(widths.iter().all(|w| (w - widths[0]).abs() < 1.5), "{widths:?}");
    }

    #[test]
    fn backspace_and_delete_take_a_whole_emoji() {
        for emoji in LONG {
            let mut rig = typed(&format!("a{emoji}{emoji}"), false, false);
            rig.key(Key::Backspace);
            assert_eq!(rig.state.text, format!("a{emoji}"));
            rig.key(Key::Home);
            rig.key(Key::ArrowRight);
            rig.key(Key::Delete);
            assert_eq!(rig.state.text, "a");
            rig.key(Key::Backspace);
            assert_eq!(rig.state.text, "");
        }
    }

    #[test]
    fn the_cursor_steps_over_an_emoji_and_never_into_it() {
        for emoji in LONG {
            let n = chars(emoji);
            let mut rig = typed(&format!("a{emoji}b"), false, false);
            let mut steps = vec![];
            for key in [Key::ArrowLeft, Key::ArrowLeft, Key::ArrowLeft, Key::ArrowRight, Key::ArrowRight] {
                rig.key(key);
                rig.idle();
                steps.push(rig.state.cursor.unwrap());
            }
            assert_eq!(steps, [1 + n, 1, 0, 1, 1 + n], "{emoji:?}");
            // A click on either half goes to that side of it.
            let picture = pictures(&rig)[0];
            for (x, index) in [(picture.left() + 2.0, 1), (picture.right() - 2.0, 1 + n)] {
                rig.click(egui::pos2(x, picture.center().y));
                rig.idle();
                assert_eq!(rig.state.cursor, Some(index), "{emoji:?}");
            }
            // And what's typed there goes beside it.
            rig.type_text("x");
            assert_eq!(rig.state.text, format!("a{emoji}xb"));
        }
    }

    #[test]
    fn emoji_wrap_with_the_text_and_keep_their_rows() {
        let text = format!("{}\n\n{}", "word 👍🏽 ".repeat(12), LONG.concat());
        let mut rig = typed("", false, true);
        rig.frame(vec![Event::Paste(text.clone())]);
        rig.idle();
        assert_eq!(rig.state.text, text);
        let (galley, pos) = rig.state.galley.clone().unwrap();
        assert!(galley.rows.len() > 4, "it wrapped");
        let mut rows = String::new();
        for row in &galley.rows {
            rows.extend(row.glyphs.iter().map(|g| g.chr));
            rows.extend(row.ends_with_newline.then_some('\n'));
        }
        assert_eq!(rows, text);
        let pictures = pictures(&rig);
        assert_eq!(pictures.len(), 12 + LONG.len());
        for (picture, emoji) in pictures.iter().zip(emoji_in(&text)) {
            let at = galley.pos_from_cursor(CCursor { index: emoji.chars.start, prefer_next_row: true });
            assert!((picture.center().y - pos.y - at.center().y).abs() < 1.5, "{:?} is on its row", emoji.text);
        }
    }

    #[test]
    fn a_password_shows_none_of_its_emoji() {
        let mut rig = typed("a👍🏽", true, false);
        assert!(pictures(&rig).is_empty());
        assert!(!rig.state.galley.as_ref().unwrap().0.text().contains('👍'));
        rig.key(Key::Backspace);
        assert_eq!(rig.state.text, "a👍");
    }

    /// A new text box made with egui's own type would be the one without emoji.
    #[test]
    fn every_text_box_in_the_app_is_this_one() {
        fn look(dir: &std::path::Path, found: &mut Vec<String>) {
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    look(&path, found);
                } else if path.extension().is_some_and(|e| e == "rs") && !path.ends_with("emoji/text_edit.rs") {
                    let code = std::fs::read_to_string(&path).unwrap();
                    for (n, line) in code.lines().enumerate() {
                        let own = ["egui::TextEdit::singleline", "egui::TextEdit::multiline", ".text_edit_singleline(", ".text_edit_multiline("];
                        if own.iter().any(|call| line.contains(call)) {
                            found.push(format!("{}:{}", path.display(), n + 1));
                        }
                    }
                }
            }
        }
        let mut found = vec![];
        look(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src")), &mut found);
        assert!(found.is_empty(), "use crate::emoji::TextEdit: {found:?}");
    }
}
