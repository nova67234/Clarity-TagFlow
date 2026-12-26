//! The training images: which files in a folder count, what is said about
//! them before a run, and how they are handed to the trainer.
//!
//! - **Any image the app shows can be trained on.** The trainer's own loader
//!   reads PNG, JPEG, WebP and BMP; an AVIF, HEIC, TIFF or camera RAW is
//!   handed over as a PNG copy made with the app's decoder. The user's own
//!   files are never changed.
//! - **Two kinds of caption.** `picture.caption` — a sentence or two, what
//!   Krea 2's text encoder reads best, and what *Write captions* makes — is
//!   used when it is there; otherwise `picture.txt`, the tag list the rest of
//!   the app keeps. Tags are never overwritten by captions.
//! - **Checked before the run, not during it.** A file that can't be read is
//!   left out (it would stop the trainer minutes in, with a Python traceback);
//!   small images and exact copies are pointed out.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

/// What the trainer's image loader reads: handed over as they are.
const NATIVE_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp"];
/// What the `image` crate reads and the trainer may not: handed over as PNG.
const CONVERTED_EXTS: &[&str] = &["jfif", "tif", "tiff"];
/// The extension of a sentence caption (the tag list is `.txt`).
pub const CAPTION_EXT: &str = "caption";
/// A short side under this many pixels is enlarged to fill its bucket.
const SMALL_SIDE: u32 = 512;
/// A copy made for the trainer is no larger than this on its long side
/// (buckets go up to 1280 px; a 45-megapixel RAW as PNG is 100 MB).
const COPY_MAX_SIDE: u32 = 2048;
/// How deep *Include subfolders* looks, and how many images it stops at — a
/// drive's root picked by mistake shouldn't be walked to the end.
const MAX_DEPTH: u32 = 6;
const MAX_IMAGES: usize = 20_000;

/// How an image gets to the trainer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ImageKind {
    /// Linked or copied as it is.
    Native,
    /// Decoded by the app and saved as a PNG copy.
    Converted,
}

fn ext_of(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase()
}

/// Whether, and how, a file named like `path` is trained on.
pub fn image_kind(path: &Path) -> Option<ImageKind> {
    let ext = ext_of(path);
    if NATIVE_EXTS.contains(&ext.as_str()) {
        Some(ImageKind::Native)
    } else if CONVERTED_EXTS.contains(&ext.as_str()) || crate::is_extended_extension(&ext) {
        Some(ImageKind::Converted)
    } else {
        None
    }
}

/// Whether a file sent as part of a dataset over Link is one training uses:
/// an image the trainer reads itself (the sender converts the others) or a
/// `.txt` caption.
pub fn is_dataset_file_name(name: &Path) -> bool {
    let ext = ext_of(name);
    NATIVE_EXTS.contains(&ext.as_str()) || ext == "txt"
}

/// A file's text when it has any (whatever its encoding's stray bytes).
fn text_of(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes).trim().to_string();
    (!text.is_empty()).then_some(text)
}

/// The caption training uses for `image`, and whether it is a sentence
/// caption (`.caption`) rather than the tag list (`.txt`).
pub fn read_caption(image: &Path) -> Option<(String, bool)> {
    if let Some(text) = text_of(&image.with_extension(CAPTION_EXT)) {
        return Some((text, true));
    }
    text_of(&image.with_extension("txt")).map(|text| (text, false))
}

/// The folder of images a run trains on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DatasetSource {
    pub dir: PathBuf,
    pub include_subfolders: bool,
}

impl DatasetSource {
    /// Just the folder itself.
    pub fn flat(dir: &Path) -> DatasetSource {
        DatasetSource { dir: dir.to_path_buf(), include_subfolders: false }
    }

    /// Every training image, in a fixed order. An error only when the folder
    /// itself can't be read.
    pub fn images(&self) -> Result<Vec<PathBuf>, String> {
        fn walk(dir: &Path, depth: u32, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?.flatten().map(|e| e.path()).collect();
            entries.sort();
            for path in entries {
                if out.len() >= MAX_IMAGES {
                    break;
                }
                if path.is_dir() {
                    let hidden = path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.'));
                    if depth > 0 && !hidden {
                        // A subfolder that can't be read is passed over.
                        let _ = walk(&path, depth - 1, out);
                    }
                } else if image_kind(&path).is_some() {
                    out.push(path);
                }
            }
            Ok(())
        }
        let mut out = Vec::new();
        let depth = if self.include_subfolders { MAX_DEPTH } else { 0 };
        walk(&self.dir, depth, &mut out).map_err(|e| format!("read dataset folder: {e}"))?;
        Ok(out)
    }
}

/// What a look at one image file found.
#[derive(Clone, Debug, PartialEq)]
struct Facts {
    /// `Some(None)`: looked at and unreadable. `None`: not looked at (a format
    /// only a full decode can open — it is found out when the copy is made).
    size: Option<Option<(u32, u32)>>,
    /// Size and both ends of the file: equal for copies of one file.
    fingerprint: Option<String>,
}

type FactsCache = HashMap<PathBuf, (u64, Option<SystemTime>, Facts)>;

/// What was found per file, kept while the file's length and time stay the
/// same: the tab reads the folder again every few seconds.
static FACTS: Mutex<Option<FactsCache>> = Mutex::new(None);

fn facts_of(path: &Path) -> Facts {
    let meta = std::fs::metadata(path).ok();
    let stamp = (meta.as_ref().map_or(0, |m| m.len()), meta.and_then(|m| m.modified().ok()));
    let known = {
        let cache = FACTS.lock().unwrap_or_else(|e| e.into_inner());
        cache.as_ref().and_then(|c| c.get(path)).filter(|(len, at, _)| (*len, *at) == stamp).map(|(_, _, f)| f.clone())
    };
    if let Some(facts) = known {
        return facts;
    }
    let ext = ext_of(path);
    let header_tells = NATIVE_EXTS.contains(&ext.as_str()) || CONVERTED_EXTS.contains(&ext.as_str());
    let facts = Facts {
        size: header_tells.then(|| image::image_dimensions(path).ok().filter(|(w, h)| *w > 0 && *h > 0)),
        fingerprint: crate::scan::fast_content_hash(path),
    };
    let mut cache = FACTS.lock().unwrap_or_else(|e| e.into_inner());
    let cache = cache.get_or_insert_with(HashMap::new);
    // A folder that was only looked at once doesn't stay in memory for good.
    if cache.len() > 4 * MAX_IMAGES {
        cache.clear();
    }
    cache.insert(path.to_path_buf(), (stamp.0, stamp.1, facts.clone()));
    facts
}

/// Summary of a scanned training dataset folder.
#[derive(Clone, Debug, Default)]
pub struct DatasetScan {
    pub image_count: usize,
    /// Images with a caption of either kind.
    pub captioned_count: usize,
    /// Of those, the ones with a sentence caption (`.caption`).
    pub sentence_count: usize,
    /// Whether the folder could be read at all.
    pub readable: bool,
    /// Images handed to the trainer as a PNG copy.
    pub converted_count: usize,
    /// Images under [`SMALL_SIDE`] on their short side.
    pub small_count: usize,
    /// Files that can't be read as images, and the name of the first.
    pub unreadable_count: usize,
    pub first_unreadable: String,
    /// Images that are a copy of an earlier one.
    pub duplicate_count: usize,
    /// The images' size on disk.
    pub total_bytes: u64,
    /// Every caption, lower-cased: what [`Self::warning`] looks the trigger
    /// word up in, so typing in the trigger field never touches the disk.
    captions: Vec<String>,
}

fn plural(n: usize) -> &'static str {
    if n == 1 { "" } else { "s" }
}

/// Whether `trigger` appears in `text` as a whole word/phrase (case-insensitive),
/// not merely as a substring inside another word (e.g. `ana` in `banana`).
fn contains_trigger(text: &str, trigger: &str) -> bool {
    let trig = trigger.trim().to_lowercase();
    if trig.is_empty() {
        return false;
    }
    let hay = text.to_lowercase();
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut from = 0;
    while let Some(rel) = hay[from..].find(&trig) {
        let start = from + rel;
        let end = start + trig.len();
        let before_ok = hay[..start].chars().next_back().is_none_or(|c| !is_word(c));
        let after_ok = hay[end..].chars().next().is_none_or(|c| !is_word(c));
        if before_ok && after_ok {
            return true;
        }
        let step = hay[start..].chars().next().map_or(1, char::len_utf8);
        from = start + step;
    }
    false
}

impl DatasetScan {
    /// What to tell the user about this folder for `trigger`, if anything.
    pub fn warning(&self, trigger: &str) -> Option<String> {
        let trig = trigger.trim();
        if !self.readable {
            Some("Folder doesn't exist or can't be read.".into())
        } else if self.image_count == 0 {
            Some("No images found in this folder.".into())
        } else if self.image_count < 8 {
            Some("Fewer than 8 images — 15–40 varied photos give much cleaner Krea 2 results.".into())
        } else if self.captioned_count == 0 {
            Some("No captions found — every image would be captioned with the trigger word alone. Write captions describes each one for you.".into())
        } else if !trig.is_empty() {
            let missing = self.captions.iter().filter(|c| !contains_trigger(c, trig)).count();
            if missing == self.captions.len() {
                Some(format!("Trigger word '{trig}' wasn't found in your captions — it will be prepended automatically during staging."))
            } else if missing > 0 {
                Some(format!(
                    "{missing} of {} captions don't include trigger word '{trig}' — it will be prepended automatically during staging.",
                    self.captions.len()
                ))
            } else {
                None
            }
        } else {
            None
        }
    }

    /// How many images a run would actually train on.
    pub fn usable_count(&self) -> usize {
        self.image_count.saturating_sub(self.unreadable_count)
    }

    /// What the look at the images themselves found, a line each.
    pub fn notes(&self) -> Vec<String> {
        let mut notes = Vec::new();
        if self.unreadable_count > 0 {
            let n = self.unreadable_count;
            notes.push(format!(
                "{n} file{} can't be read as an image and will be left out ({}{}).",
                plural(n),
                self.first_unreadable,
                if n > 1 { ", …" } else { "" }
            ));
        }
        if self.small_count > 0 {
            let n = self.small_count;
            notes.push(format!(
                "{n} image{} under {SMALL_SIDE} px on the short side: enlarged to fit, which teaches blur.",
                if n == 1 { " is" } else { "s are" }
            ));
        }
        if self.duplicate_count > 0 {
            let n = self.duplicate_count;
            notes.push(format!(
                "{n} image{} an exact copy of another: each copy counts twice.",
                if n == 1 { " is" } else { "s are" }
            ));
        }
        if self.converted_count > 0 {
            let n = self.converted_count;
            notes.push(format!("{n} image{} (AVIF, HEIC, TIFF or camera RAW) will be copied as PNG for the trainer.", plural(n)));
        }
        if self.captioned_count > 0 && self.sentence_count == 0 {
            notes.push("The captions are tag lists (.txt). Krea 2 learns best from sentences — Write captions adds one beside each image and leaves the tags as they are.".into());
        }
        notes
    }
}

/// Look through the folder for training images and their captions. Reads
/// every caption and each image's header, so call it off the UI thread.
pub fn scan_dataset(source: &DatasetSource) -> DatasetScan {
    let mut scan = DatasetScan::default();
    let Ok(images) = source.images() else {
        return scan;
    };
    scan.readable = true;
    let mut seen: HashMap<String, ()> = HashMap::new();
    for image in &images {
        scan.image_count += 1;
        scan.total_bytes += std::fs::metadata(image).map(|m| m.len()).unwrap_or(0);
        if image_kind(image) == Some(ImageKind::Converted) {
            scan.converted_count += 1;
        }
        let facts = facts_of(image);
        match facts.size {
            Some(None) => {
                scan.unreadable_count += 1;
                if scan.first_unreadable.is_empty() {
                    scan.first_unreadable = image.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                }
                continue;
            }
            Some(Some((w, h))) if w.min(h) < SMALL_SIDE => scan.small_count += 1,
            _ => {}
        }
        if let Some(print) = facts.fingerprint
            && seen.insert(print, ()).is_some()
        {
            scan.duplicate_count += 1;
        }
        if let Some((text, sentence)) = read_caption(image) {
            scan.captioned_count += 1;
            scan.sentence_count += usize::from(sentence);
            scan.captions.push(text.to_lowercase());
        }
    }
    scan
}

/// The images in `source` that have no sentence caption yet (or all of them).
pub fn images_to_caption(source: &DatasetSource, redo_all: bool) -> Result<Vec<PathBuf>, String> {
    Ok(source
        .images()?
        .into_iter()
        .filter(|image| redo_all || text_of(&image.with_extension(CAPTION_EXT)).is_none())
        .collect())
}

/// An image, ready for the trainer.
enum Ready {
    /// The file itself, with its (lower-case) extension.
    AsIs(String),
    /// A PNG copy.
    Png(Vec<u8>),
}

fn prepare(image: &Path) -> Result<Ready, String> {
    match image_kind(image) {
        Some(ImageKind::Native) => match image::image_dimensions(image) {
            Ok((w, h)) if w > 0 && h > 0 => Ok(Ready::AsIs(ext_of(image))),
            Ok(_) => Err("it has no pixels".into()),
            Err(e) => Err(e.to_string()),
        },
        Some(ImageKind::Converted) => {
            let mut picture = crate::image_cache::open_oriented(image).map_err(|e| e.to_string())?;
            if picture.width().max(picture.height()) > COPY_MAX_SIDE {
                picture = picture.resize(COPY_MAX_SIDE, COPY_MAX_SIDE, image::imageops::FilterType::Lanczos3);
            }
            let mut png = Vec::new();
            image::DynamicImage::ImageRgb8(picture.to_rgb8())
                .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
                .map_err(|e| e.to_string())?;
            Ok(Ready::Png(png))
        }
        None => Err("not an image this app trains on".into()),
    }
}

/// The caption an image is trained with: its own, with the trigger word in
/// front when it isn't in it; the trigger word alone when it has none.
fn caption_for(image: &Path, trigger: &str) -> String {
    let trig = trigger.trim();
    match read_caption(image) {
        None if trig.is_empty() => "a photograph".to_string(),
        None => trig.to_string(),
        Some((text, _)) if !trig.is_empty() && !contains_trigger(&text, trig) => {
            format!("{trig}, {text}")
        }
        Some((text, _)) => text,
    }
}

fn short_name(image: &Path) -> String {
    image.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Stage a clean per-run dataset folder: each image linked, copied or
/// converted under a plain name, each with a `.txt` caption that carries the
/// trigger word. The user's own folder is never changed. A file that can't be
/// read is left out and said so through `log`. Returns how many were staged.
pub fn stage(source: &DatasetSource, staged_dir: &Path, trigger: &str, log: &mut dyn FnMut(String)) -> Result<usize, String> {
    std::fs::create_dir_all(staged_dir).map_err(|e| format!("create staged dataset: {e}"))?;
    let mut count = 0usize;
    for (idx, src) in source.images()?.iter().enumerate() {
        let stem = format!("img_{idx:04}");
        match prepare(src) {
            Ok(Ready::AsIs(ext)) => {
                let dst = staged_dir.join(format!("{stem}.{ext}"));
                if std::fs::hard_link(src, &dst).is_err() {
                    std::fs::copy(src, &dst).map_err(|e| format!("copy {}: {e}", src.display()))?;
                }
            }
            Ok(Ready::Png(png)) => {
                std::fs::write(staged_dir.join(format!("{stem}.png")), png).map_err(|e| format!("write {stem}.png: {e}"))?;
            }
            Err(why) => {
                log(format!("Left out {}: {why}", short_name(src)));
                continue;
            }
        }
        std::fs::write(staged_dir.join(format!("{stem}.txt")), caption_for(src, trigger)).map_err(|e| format!("write caption: {e}"))?;
        count += 1;
    }
    if count == 0 {
        return Err("No training images found in the selected folder.".into());
    }
    Ok(count)
}

/// Pack the dataset for a Link host: an uncompressed zip (images are already
/// compressed) of what [`stage`] would stage — the same plain names, the same
/// PNG copies — with each image's caption as its `.txt`. The host adds the
/// trigger word. At most `max_files` files and `max_bytes` in all, which is
/// what a host accepts.
pub fn pack_zip(source: &DatasetSource, zip_path: &Path, max_files: usize, max_bytes: u64) -> Result<usize, String> {
    let images = source.images()?;
    if images.is_empty() {
        return Err("No images found in the selected training folder.".into());
    }
    let too_big = |files: usize, bytes: u64| {
        format!(
            "This folder is too big to send over Link ({files} images, {:.1} GB — up to {} images and {:.0} GB). Train on fewer or smaller images.",
            bytes as f64 / (1u64 << 30) as f64,
            max_files / 2,
            max_bytes as f64 / (1u64 << 30) as f64
        )
    };
    // Say so here, before any packing, when the files as they are can't fit.
    let on_disk: u64 = images.iter().map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)).sum();
    let as_is: u64 = images
        .iter()
        .filter(|p| image_kind(p) == Some(ImageKind::Native))
        .map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .sum();
    if images.len() * 2 > max_files || as_is > max_bytes {
        return Err(too_big(images.len(), on_disk));
    }

    if let Some(parent) = zip_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create zip dir: {e}"))?;
    }
    let file = std::fs::File::create(zip_path).map_err(|e| format!("create dataset zip: {e}"))?;
    let mut zw = zip::ZipWriter::new(file);
    let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let mut count = 0usize;
    // (The archive adds a little per file on top of the files themselves.)
    let mut written = 0u64;
    for (idx, src) in images.iter().enumerate() {
        let stem = format!("img_{idx:04}");
        match prepare(src) {
            Ok(Ready::AsIs(ext)) => {
                let mut img = std::fs::File::open(src).map_err(|e| format!("read {}: {e}", src.display()))?;
                zw.start_file(format!("{stem}.{ext}"), opts).map_err(|e| e.to_string())?;
                written += std::io::copy(&mut img, &mut zw).map_err(|e| format!("read {}: {e}", src.display()))?;
            }
            Ok(Ready::Png(png)) => {
                zw.start_file(format!("{stem}.png"), opts).map_err(|e| e.to_string())?;
                zw.write_all(&png).map_err(|e| e.to_string())?;
                written += png.len() as u64;
            }
            // The host would only stumble over it.
            Err(_) => continue,
        }
        if let Some((caption, _)) = read_caption(src) {
            zw.start_file(format!("{stem}.txt"), opts).map_err(|e| e.to_string())?;
            zw.write_all(caption.as_bytes()).map_err(|e| e.to_string())?;
            written += caption.len() as u64;
        }
        count += 1;
        written += 512;
        if written > max_bytes {
            drop(zw);
            let _ = std::fs::remove_file(zip_path);
            return Err(too_big(images.len(), written.max(on_disk)));
        }
    }
    zw.finish().map_err(|e| e.to_string())?;
    if count == 0 {
        let _ = std::fs::remove_file(zip_path);
        return Err("None of the images in the selected folder can be read.".into());
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("clarity_dataset_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A real picture, `side` pixels square, different for each `shade`.
    fn picture(path: &Path, side: u32, shade: u8) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        image::RgbImage::from_fn(side, side, |x, y| image::Rgb([shade, (x % 256) as u8, (y % 256) as u8])).save(path).unwrap();
    }

    #[test]
    fn typing_a_trigger_word_reads_the_scan_not_the_disk() {
        let dir = scratch("trigger");
        for i in 0..8u8 {
            picture(&dir.join(format!("{i}.png")), 16, i);
            std::fs::write(dir.join(format!("{i}.txt")), "OHWX woman, red dress").unwrap();
        }
        let scan = scan_dataset(&DatasetSource::flat(&dir));
        assert_eq!((scan.image_count, scan.captioned_count, scan.sentence_count), (8, 8, 0));
        // The folder is gone: what is said about a trigger word comes from
        // the scan, whatever is typed.
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(scan.warning("ohwx"), None);
        assert_eq!(scan.warning(" Ohwx "), None);
        assert!(scan.warning("sks").is_some_and(|w| w.contains("'sks' wasn't found")));
        assert_eq!(scan.warning(""), None);
    }

    #[test]
    fn a_sentence_caption_wins_over_the_tag_list() {
        let dir = scratch("captions");
        picture(&dir.join("a.png"), 16, 1);
        assert_eq!(read_caption(&dir.join("a.png")), None);
        std::fs::write(dir.join("a.txt"), "1girl, smile, outdoors\n").unwrap();
        assert_eq!(read_caption(&dir.join("a.png")), Some(("1girl, smile, outdoors".into(), false)));
        std::fs::write(dir.join("a.caption"), "A woman smiling in a sunlit park.").unwrap();
        assert_eq!(read_caption(&dir.join("a.png")), Some(("A woman smiling in a sunlit park.".into(), true)));
        // An empty one doesn't hide the tags.
        std::fs::write(dir.join("a.caption"), "  \n").unwrap();
        assert_eq!(read_caption(&dir.join("a.png")), Some(("1girl, smile, outdoors".into(), false)));
        // The tag file was never touched.
        assert_eq!(std::fs::read_to_string(dir.join("a.txt")).unwrap(), "1girl, smile, outdoors\n");

        assert_eq!(caption_for(&dir.join("a.png"), "mira"), "mira, 1girl, smile, outdoors");
        assert_eq!(caption_for(&dir.join("a.png"), "SMILE"), "1girl, smile, outdoors");
        assert_eq!(caption_for(&dir.join("missing.png"), "mira"), "mira");
        assert_eq!(caption_for(&dir.join("missing.png"), " "), "a photograph");
        // Substring inside another word must NOT count as the trigger word.
        std::fs::write(dir.join("sub.caption"), "A woman eating a banana in portrait light.").unwrap();
        assert_eq!(caption_for(&dir.join("sub.png"), "ana"), "ana, A woman eating a banana in portrait light.");
        assert_eq!(caption_for(&dir.join("sub.png"), "art"), "art, A woman eating a banana in portrait light.");
        assert_eq!(caption_for(&dir.join("sub.png"), "portrait"), "A woman eating a banana in portrait light.");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trigger_warning_checks_word_boundaries_and_partial_coverage() {
        let dir = scratch("trigger_bounds");
        for i in 0..8u8 {
            picture(&dir.join(format!("{i}.png")), 16, i);
            let caption = if i == 0 { "ana, sitting on a chair" } else { "eating a banana" };
            std::fs::write(dir.join(format!("{i}.txt")), caption).unwrap();
        }
        let scan = scan_dataset(&DatasetSource::flat(&dir));
        assert!(scan.warning("ana").is_some_and(|w| w.contains("7 of 8 captions")));
        assert!(scan.warning("nan").is_some_and(|w| w.contains("'nan' wasn't found")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn subfolders_are_read_only_when_asked() {
        let dir = scratch("subfolders");
        picture(&dir.join("top.png"), 16, 1);
        picture(&dir.join("poses").join("standing.jpg"), 16, 2);
        picture(&dir.join("poses").join("deeper").join("sitting.webp"), 16, 3);
        picture(&dir.join(".thumbnails").join("hidden.png"), 16, 4);
        std::fs::write(dir.join("poses").join("notes.md"), "not an image").unwrap();

        let flat = DatasetSource::flat(&dir);
        assert_eq!(flat.images().unwrap(), vec![dir.join("top.png")]);
        let deep = DatasetSource { dir: dir.clone(), include_subfolders: true };
        let names: Vec<String> = deep.images().unwrap().iter().map(|p| short_name(p)).collect();
        assert_eq!(names, ["sitting.webp", "standing.jpg", "top.png"]);
        assert_eq!(scan_dataset(&deep).image_count, 3);
        // A folder that isn't there is an error, not an empty dataset.
        assert!(DatasetSource::flat(&dir.join("missing")).images().is_err());
        assert!(!scan_dataset(&DatasetSource::flat(&dir.join("missing"))).readable);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_images_themselves_are_checked() {
        let dir = scratch("checks");
        for i in 0..8u8 {
            picture(&dir.join(format!("good_{i}.png")), 600, i);
            std::fs::write(dir.join(format!("good_{i}.txt")), "mira, 1girl").unwrap();
        }
        picture(&dir.join("tiny.png"), 200, 90);
        picture(&dir.join("scan.tif"), 600, 91);
        std::fs::copy(dir.join("good_0.png"), dir.join("good_0_copy.png")).unwrap();
        std::fs::write(dir.join("broken.jpg"), b"this is not a jpeg").unwrap();

        let scan = scan_dataset(&DatasetSource::flat(&dir));
        assert_eq!(scan.image_count, 12);
        assert_eq!((scan.unreadable_count, scan.first_unreadable.as_str()), (1, "broken.jpg"));
        assert_eq!(scan.usable_count(), 11);
        assert_eq!((scan.small_count, scan.duplicate_count, scan.converted_count), (1, 1, 1));
        assert_eq!((scan.captioned_count, scan.sentence_count), (8, 0));
        let notes = scan.notes().join("\n");
        for part in ["can't be read as an image", "broken.jpg", "under 512 px", "exact copy", "copied as PNG", "tag lists"] {
            assert!(notes.contains(part), "missing {part:?} in:\n{notes}");
        }
        // The trigger word is in the captions: nothing to warn about.
        assert_eq!(scan.warning("mira"), None);

        // With sentence captions the tag-list note goes.
        std::fs::write(dir.join("good_1.caption"), "mira standing in a field").unwrap();
        let scan = scan_dataset(&DatasetSource::flat(&dir));
        assert_eq!((scan.captioned_count, scan.sentence_count), (8, 1));
        assert!(!scan.notes().join("\n").contains("tag lists"));
        // A clean folder has no notes at all.
        let clean = scratch("checks_clean");
        picture(&clean.join("one.png"), 600, 1);
        assert!(scan_dataset(&DatasetSource::flat(&clean)).notes().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&clean);
    }

    #[test]
    fn staging_converts_what_the_trainer_cant_read_and_leaves_out_what_nobody_can() {
        let dir = scratch("stage");
        let src = dir.join("my photos");
        picture(&src.join("a.JPG"), 64, 1);
        picture(&src.join("b.tiff"), 64, 2);
        picture(&src.join("d.png"), 64, 3);
        std::fs::write(src.join("c.png"), b"not a png at all").unwrap();
        std::fs::write(src.join("a.txt"), "a woman smiling\n").unwrap();
        std::fs::write(src.join("b.caption"), "mira reading a book").unwrap();
        std::fs::write(src.join("b.txt"), "1girl, book").unwrap();

        let staged = dir.join("staged");
        let mut log = Vec::new();
        let count = stage(&DatasetSource::flat(&src), &staged, "mira", &mut |line| log.push(line)).unwrap();
        assert_eq!(count, 3);
        assert_eq!(log.len(), 1);
        assert!(log[0].starts_with("Left out c.png"), "{}", log[0]);
        // Read by the trainer as it is: the very same bytes.
        assert_eq!(std::fs::read(staged.join("img_0000.jpg")).unwrap(), std::fs::read(src.join("a.JPG")).unwrap());
        assert_eq!(std::fs::read_to_string(staged.join("img_0000.txt")).unwrap(), "mira, a woman smiling");
        // A TIFF becomes a PNG the trainer can open, same picture.
        let copy = image::open(staged.join("img_0001.png")).unwrap().to_rgb8();
        assert_eq!(copy, image::open(src.join("b.tiff")).unwrap().to_rgb8());
        assert_eq!(std::fs::read_to_string(staged.join("img_0001.txt")).unwrap(), "mira reading a book");
        // The unreadable one left no file and no caption behind.
        assert!(!staged.join("img_0002.png").exists() && !staged.join("img_0002.txt").exists());
        assert_eq!(std::fs::read_to_string(staged.join("img_0003.txt")).unwrap(), "mira");
        // Nothing in the user's folder changed.
        assert_eq!(std::fs::read_to_string(src.join("a.txt")).unwrap(), "a woman smiling\n");
        assert!(!src.join("d.txt").exists() && !src.join("d.caption").exists());

        // A folder with nothing usable is an error.
        let none = dir.join("none");
        std::fs::create_dir_all(&none).unwrap();
        std::fs::write(none.join("x.png"), b"nope").unwrap();
        assert!(stage(&DatasetSource::flat(&none), &dir.join("staged_none"), "", &mut |_| {}).unwrap_err().contains("No training images"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_large_copy_is_made_smaller() {
        let dir = scratch("large");
        picture(&dir.join("huge.tif"), 2600, 5);
        let Ok(Ready::Png(png)) = prepare(&dir.join("huge.tif")) else { panic!("a TIFF is converted") };
        let copy = image::load_from_memory(&png).unwrap();
        assert_eq!((copy.width(), copy.height()), (COPY_MAX_SIDE, COPY_MAX_SIDE));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_archive_for_a_link_host_holds_what_staging_would() {
        let dir = scratch("zip");
        let src = dir.join("src");
        picture(&src.join("a.png"), 32, 1);
        picture(&src.join("b.tif"), 32, 2);
        std::fs::write(src.join("broken.webp"), b"no").unwrap();
        std::fs::write(src.join("a.caption"), "a red square").unwrap();
        std::fs::write(src.join("a.txt"), "red, square").unwrap();
        let zip_path = dir.join("out").join("dataset.zip");
        assert_eq!(pack_zip(&DatasetSource::flat(&src), &zip_path, 100, 1 << 20), Ok(2));

        let mut archive = zip::ZipArchive::new(std::fs::File::open(&zip_path).unwrap()).unwrap();
        let mut names: Vec<String> = (0..archive.len()).map(|i| archive.by_index(i).unwrap().enclosed_name().unwrap().to_string_lossy().into_owned()).collect();
        names.sort();
        assert_eq!(names, ["img_0000.png", "img_0000.txt", "img_0001.png"]);
        assert!(names.iter().all(|n| is_dataset_file_name(Path::new(n))));
        let mut caption = String::new();
        std::io::Read::read_to_string(&mut archive.by_name("img_0000.txt").unwrap(), &mut caption).unwrap();
        assert_eq!(caption, "a red square");

        // Too many files, or too many bytes, is said before (or as) it is packed.
        assert!(pack_zip(&DatasetSource::flat(&src), &dir.join("many.zip"), 4, 1 << 20).unwrap_err().contains("too big"));
        let small = dir.join("small.zip");
        assert!(pack_zip(&DatasetSource::flat(&src), &small, 100, 64).unwrap_err().contains("too big"));
        assert!(!small.exists());
        // An empty folder.
        let empty = dir.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(pack_zip(&DatasetSource::flat(&empty), &dir.join("e.zip"), 100, 1 << 20).unwrap_err().contains("No images"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn images_still_to_caption_are_the_ones_without_a_sentence() {
        let dir = scratch("todo");
        for (i, name) in ["a.png", "b.png", "c.png"].iter().enumerate() {
            picture(&dir.join(name), 16, i as u8);
        }
        std::fs::write(dir.join("a.caption"), "done already").unwrap();
        std::fs::write(dir.join("b.txt"), "tags, only").unwrap();
        let source = DatasetSource::flat(&dir);
        assert_eq!(images_to_caption(&source, false).unwrap(), vec![dir.join("b.png"), dir.join("c.png")]);
        assert_eq!(images_to_caption(&source, true).unwrap().len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
