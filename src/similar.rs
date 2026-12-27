//! Similar images: a button in the corner of the image on show that finds the
//! ones in the list that look like it, best first (Settings → Files & Safety →
//! Advanced settings). They're in a strip under the viewer, or in the Gallery
//! layout in the gallery itself (`gallery::show_similar`).
//!
//! A [`Model`], run by fastembed, turns each image into a few hundred numbers
//! that say what's in it; two images are as alike as those point the same way.
//! With both models picked ([`Pick`]) it's the average of what each finds. An
//! image is read once by each model: its numbers are kept in a file of the
//! model's with the app's data, for as long as the image doesn't change, so a
//! folder looked through before answers at once and without loading the model.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex, MutexGuard};

use eframe::egui;
use egui::{Color32, RichText};
use fastembed::{ImageEmbedding, ImageInitOptionsUserDefined, UserDefinedImageEmbeddingModel};

use crate::ai_models::DownloadHandle;
use crate::image_cache::{Cached, ImageCache};
use crate::theme::{MUTED, TEXT};

/// A model's file, in its folder in the Model Manager.
pub const MODEL_FILE: &str = "model.onnx";

/// What a search goes by: picked in Settings → Advanced settings.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Pick {
    #[default]
    Clip,
    DinoV2,
    /// The two together: images are as alike as they find them on average.
    Both,
}

impl Pick {
    pub const ALL: [Pick; 3] = [Pick::Clip, Pick::DinoV2, Pick::Both];

    pub const fn name(self) -> &'static str {
        match self {
            Pick::Clip => Model::Clip.name(),
            Pick::DinoV2 => Model::DinoV2.name(),
            Pick::Both => "Both",
        }
    }

    pub const fn models(self) -> &'static [Model] {
        match self {
            Pick::Clip => &[Model::Clip],
            Pick::DinoV2 => &[Model::DinoV2],
            Pick::Both => &Model::ALL,
        }
    }

    /// How big a download it is.
    pub fn mb(self) -> u32 {
        self.models().iter().map(|m| m.mb()).sum()
    }
}

/// A model that compares images.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Model {
    /// OpenAI's CLIP ViT-B/32: goes by what's in a picture.
    #[default]
    Clip,
    /// Meta's DINOv2 ViT-B/14: goes by how it looks.
    DinoV2,
}

impl Model {
    const ALL: [Model; 2] = [Model::Clip, Model::DinoV2];

    const fn name(self) -> &'static str {
        match self {
            Model::Clip => "CLIP",
            Model::DinoV2 => "DINOv2",
        }
    }

    /// Its folder in the Model Manager.
    pub const fn folder(self) -> &'static str {
        match self {
            Model::Clip => "clip-vit-b32-vision-onnx",
            Model::DinoV2 => "dinov2-base-onnx",
        }
    }

    /// How big a download it is.
    const fn mb(self) -> u32 {
        match self {
            Model::Clip => 352,
            Model::DinoV2 => 347,
        }
    }

    /// Where it is on this PC, if it is.
    fn file(self) -> Option<PathBuf> {
        crate::tagger::resolve(self.folder(), MODEL_FILE)
    }

    /// Numbers per image.
    const fn dim(self) -> usize {
        match self {
            Model::Clip => 512,
            Model::DinoV2 => 768,
        }
    }

    /// How alike two images are when it finds them `a` alike, on the one
    /// scale for both models: [`ALIKE`] is just similar, 1 the same.
    ///
    /// CLIP's own is that scale. DINOv2 finds pictures with nothing in common
    /// 0–0.1 alike (CLIP 0.5–0.65) and ones of the same kind 0.2 and up, by
    /// the `real_pictures` test.
    fn score(self, a: f32) -> f32 {
        let similar_from = match self {
            Model::Clip => ALIKE,
            Model::DinoV2 => 0.2,
        };
        1.0 - (1.0 - a) * (1.0 - ALIKE) / (1.0 - similar_from)
    }

    /// The file its images' numbers are kept in.
    const fn kept_as(self) -> &'static str {
        match self {
            Model::Clip => "similar_images.bin",
            Model::DinoV2 => "similar_images_dinov2.bin",
        }
    }

    /// How it wants its pictures: whole, squeezed to 224 × 224, with the
    /// colours of the `preprocessor_config.json` published beside it.
    fn preprocessor(self) -> String {
        let (mean, std) = match self {
            Model::Clip => ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
            Model::DinoV2 => ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        };
        serde_json::json!({
            "image_processor_type": "CLIPImageProcessor",
            "do_resize": true, "size": { "shortest_edge": 224 }, "resample": 3,
            "do_center_crop": true, "crop_size": { "height": 224, "width": 224 },
            "do_rescale": true, "rescale_factor": 1.0 / 255.0,
            "do_normalize": true, "image_mean": mean, "image_std": std,
        })
        .to_string()
    }
}

/// Images are read at this size: the models squeeze them to 224 × 224.
const READ_EDGE: u32 = 448;
/// Images read and looked at together.
const BATCH: usize = 16;
/// Less alike than this isn't similar, and this many are plenty.
const ALIKE: f32 = 0.72;
const MOST: usize = 60;
/// Images whose numbers are kept on disk (1 or 1.5 KB each).
const KEPT: usize = 50_000;

// ---------------------------------------------------------------------------
// What each image looks like, as numbers
// ---------------------------------------------------------------------------

/// An image's numbers: a direction (their squares add up to 1), as fractions
/// of `i16::MAX`.
type Look = Arc<[i16]>;

fn pack(v: &[f32]) -> Look {
    let len = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(f32::MIN_POSITIVE);
    v.iter().map(|x| (x / len * f32::from(i16::MAX)).round() as i16).collect()
}

/// How alike two images are: 1 = the same.
fn alike(a: &[i16], b: &[i16]) -> f32 {
    let dot: i64 = a.iter().zip(b).map(|(a, b)| i64::from(i32::from(*a) * i32::from(*b))).sum();
    (dot as f64 / f64::from(i16::MAX).powi(2)) as f32
}

/// What tells a file from a later one at the same path: when it was last
/// written (in nanoseconds) and its length. `None`: a zip entry.
type Stamp = Option<(u64, u64)>;

fn stamp(path: &Path) -> Stamp {
    let (time, len) = crate::image_cache::file_stamp(path)?;
    let since = time.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    Some((since.as_nanos() as u64, len))
}

/// The images a model has read so far.
#[derive(Default)]
struct Known {
    model: Model,
    /// Where they're kept between runs of the app.
    file: Option<PathBuf>,
    loaded: bool,
    looks: HashMap<PathBuf, (Stamp, Look)>,
}

const MAGIC: &[u8; 8] = b"CTSIMIL1";

impl Known {
    /// The look of the image at `path`, whose stamp is `now`.
    fn of(&self, path: &Path, now: Stamp) -> Option<Look> {
        let (then, look) = self.looks.get(path)?;
        (*then == now).then(|| look.clone())
    }

    /// Read what earlier runs kept. A file that isn't right is started over.
    fn load(&mut self) {
        if std::mem::replace(&mut self.loaded, true) {
            return;
        }
        let Some(bytes) = self.file.as_ref().and_then(|f| std::fs::read(f).ok()) else { return };
        for (path, then, look) in parse(&bytes, self.model.dim()).unwrap_or_default() {
            self.looks.entry(path).or_insert((Some(then), look));
        }
    }

    /// Keep them for the next run: `first` — the images just looked through —
    /// before any others, once there are too many. Entries of a zip never go
    /// on disk: a locked one's names are nobody else's business.
    fn save(&self, first: &[PathBuf]) -> std::io::Result<()> {
        let Some(file) = &self.file else { return Ok(()) };
        let firsts: std::collections::HashSet<&PathBuf> = first.iter().collect();
        let on_disk = || self.looks.iter().filter_map(|(p, (then, look))| Some((p, (*then)?, look)));
        let (now, before): (Vec<_>, Vec<_>) = on_disk().partition(|(p, ..)| firsts.contains(p));
        let mut out = MAGIC.to_vec();
        for (path, (time, len), look) in now.into_iter().chain(before).take(KEPT) {
            let Some(name) = path.to_str() else { continue };
            out.extend((name.len() as u32).to_le_bytes());
            out.extend(name.as_bytes());
            out.extend(time.to_le_bytes());
            out.extend(len.to_le_bytes());
            out.extend(look.iter().flat_map(|x| x.to_le_bytes()));
        }
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let part = file.with_extension("part");
        std::fs::File::create(&part)?.write_all(&out)?;
        std::fs::rename(&part, file)
    }
}

/// An image in a model's file: its path, its own file's stamp and its look.
type Kept = (PathBuf, (u64, u64), Look);

/// A model's file, image by image, `dim` numbers each. `None` if it's damaged.
fn parse(bytes: &[u8], dim: usize) -> Option<Vec<Kept>> {
    let mut rest = bytes.strip_prefix(MAGIC)?;
    let mut out = Vec::new();
    while !rest.is_empty() {
        let mut take = |n: usize| {
            let (a, b) = rest.split_at_checked(n)?;
            rest = b;
            Some(a)
        };
        let name_len = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
        let path = PathBuf::from(std::str::from_utf8(take(name_len)?).ok()?);
        let time = u64::from_le_bytes(take(8)?.try_into().ok()?);
        let len = u64::from_le_bytes(take(8)?.try_into().ok()?);
        let look = take(dim * 2)?.as_chunks().0.iter().map(|c| i16::from_le_bytes(*c)).collect();
        out.push((path, (time, len), look));
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Looking
// ---------------------------------------------------------------------------

/// A model, loaded.
struct Eyes(ImageEmbedding, Model);

impl Eyes {
    fn open(model: Model, file: &Path) -> Result<Eyes, String> {
        let mut bytes = Vec::new();
        std::fs::File::open(file)
            .and_then(|mut f| f.read_to_end(&mut bytes))
            .map_err(|e| format!("Couldn't read the model: {e}"))?;
        // Half the processor: the app goes on being used meanwhile.
        let threads = std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(1, 8));
        let ours = UserDefinedImageEmbeddingModel::new(bytes, model.preprocessor().into_bytes());
        let options = ImageInitOptionsUserDefined::new().with_intra_threads(threads);
        ImageEmbedding::try_new_from_user_defined(ours, options)
            .map(|eyes| Eyes(eyes, model))
            .map_err(|e| format!("Couldn't load the model: {e}"))
    }

    fn look(&mut self, images: Vec<image::RgbImage>) -> Result<Vec<Look>, String> {
        let images = images.into_iter().map(image::DynamicImage::from).collect();
        let looks = self.0.embed_images(images).map_err(|e| format!("Couldn't look at an image: {e}"))?;
        if looks.iter().any(|l| l.len() != self.1.dim()) {
            return Err("The model isn't the one it should be.".to_string());
        }
        Ok(looks.iter().map(|l| pack(l)).collect())
    }
}

/// `paths` read, a few at a time; `None` for one that can't be.
fn read_all(paths: &[PathBuf]) -> Vec<Option<image::RgbImage>> {
    let threads = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(1, 4));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<Mutex<Option<image::RgbImage>>> = paths.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads.min(paths.len()) {
            s.spawn(|| {
                while let Some(i) = Some(next.fetch_add(1, Ordering::Relaxed)).filter(|i| *i < paths.len()) {
                    // A decoder that panics on a damaged file costs that file.
                    let read = std::panic::catch_unwind(|| crate::image_cache::decode_small(&paths[i], READ_EDGE));
                    *out[i].lock().unwrap_or_else(|e| e.into_inner()) = read.ok().flatten();
                }
            });
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
}

/// A model in a search: its file, the images it has read, and the model itself
/// once there are more to read.
struct Reader {
    model: Model,
    file: PathBuf,
    known: Arc<Mutex<Known>>,
    eyes: Option<Eyes>,
}

impl Reader {
    fn new(model: Model, file: PathBuf, known: &Arc<Mutex<Known>>) -> Self {
        Reader { model, file, known: known.clone(), eyes: None }
    }

    fn known(&self) -> MutexGuard<'_, Known> {
        self.known.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn look(&mut self, images: Vec<image::RgbImage>) -> Result<Vec<Look>, String> {
        match &mut self.eyes {
            Some(eyes) => eyes.look(images),
            None => self.eyes.insert(Eyes::open(self.model, &self.file)?).look(images),
        }
    }
}

/// An image in a search, as it was at its stamp: its look by each of the
/// models, `None` by one that hasn't read it.
struct Seen {
    path: PathBuf,
    then: Stamp,
    looks: Vec<Option<Look>>,
}

impl Seen {
    fn by(readers: &[Reader], path: &Path) -> Seen {
        let then = stamp(path);
        let looks = readers.iter().map(|r| r.known().of(path, then)).collect();
        Seen { path: path.to_path_buf(), then, looks }
    }

    /// How alike it and `other` are: what the models find, on average. `None`
    /// until each has read both.
    fn alike(&self, other: &Seen, readers: &[Reader]) -> Option<f32> {
        let mut sum = 0.0;
        for (r, (a, b)) in readers.iter().zip(self.looks.iter().zip(&other.looks)) {
            sum += r.model.score(alike(a.as_ref()?, b.as_ref()?));
        }
        Some(sum / readers.len() as f32)
    }
}

/// Have each model read those of `images` it hasn't.
fn read_new(readers: &mut [Reader], images: &mut [(Seen, image::RgbImage)]) -> Result<(), String> {
    for (i, reader) in readers.iter_mut().enumerate() {
        let mut new: Vec<_> = images.iter_mut().filter(|(seen, _)| seen.looks[i].is_none()).collect();
        if new.is_empty() {
            continue;
        }
        let looks = reader.look(new.iter().map(|(_, image)| image.clone()).collect())?;
        let mut known = reader.known();
        for ((seen, _), look) in new.iter_mut().zip(looks) {
            known.looks.insert(seen.path.clone(), (seen.then, look.clone()));
            seen.looks[i] = Some(look);
        }
    }
    Ok(())
}

#[derive(Debug)]
enum Note {
    /// This many of the images still to be read, are.
    Read { done: usize, of: usize },
    /// Images, and how alike each is ([`Model::score`]).
    Found(Vec<(PathBuf, f32)>),
    Done(Option<String>),
}

/// Compare every one of `pool` with `image`, telling what's found as it goes.
fn search(
    image: &Path,
    pool: &[PathBuf],
    readers: &mut [Reader],
    cancel: &AtomicBool,
    tell: &dyn Fn(Note),
) -> Result<(), String> {
    for r in &*readers {
        r.known().load();
    }

    let mut me = Seen::by(readers, image);
    if me.looks.contains(&None) {
        let read = read_all(&[image.to_path_buf()]).pop().flatten().ok_or("Couldn't read this image.")?;
        let mut new = [(me, read)];
        read_new(readers, &mut new)?;
        [(me, _)] = new;
    }

    let mut found = Vec::new();
    let mut unread = Vec::new();
    for p in pool.iter().filter(|p| *p != image) {
        match Seen::by(readers, p).alike(&me, readers) {
            Some(a) => found.push((p.clone(), a)),
            None => unread.push(p.clone()),
        }
    }
    tell(Note::Found(found));

    let mut read = 0;
    let mut result = Ok(());
    for batch in unread.chunks(BATCH) {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        tell(Note::Read { done: read, of: unread.len() });
        // (Their stamps from before they're read.)
        let seen: Vec<Seen> = batch.iter().map(|p| Seen::by(readers, p)).collect();
        let mut images: Vec<_> =
            seen.into_iter().zip(read_all(batch)).filter_map(|(seen, image)| Some((seen, image?))).collect();
        read += batch.len();
        result = read_new(readers, &mut images);
        if result.is_err() {
            break;
        }
        let found = images.into_iter().filter_map(|(seen, _)| {
            let a = seen.alike(&me, readers)?;
            Some((seen.path, a))
        });
        tell(Note::Found(found.collect()));
    }
    for r in readers.iter().filter(|r| r.eyes.is_some()) {
        // Not keeping them only means reading them again next time.
        let _ = r.known().save(pool);
    }
    result
}

// ---------------------------------------------------------------------------
// The models on this PC
// ---------------------------------------------------------------------------

/// How a model stands, for its row in Settings.
#[derive(Clone, PartialEq, Debug)]
pub enum Have {
    Here,
    /// On its way, this many percent there.
    Getting(u32),
    No,
    /// Its last download failed.
    Failed(String),
}

/// The models' downloads started from Settings.
#[derive(Default)]
pub struct Downloads {
    /// In the order of [`Model::ALL`], as are the ones below.
    started: [Option<DownloadHandle>; 2],
    /// How the models stand in a test, which downloads nothing.
    #[cfg(test)]
    pub pretend: Option<[Have; 2]>,
}

impl Downloads {
    /// How the models of `pick` stand, as one.
    pub fn have(&self, pick: Pick) -> Have {
        let each: Vec<Have> = pick.models().iter().map(|m| self.model(*m)).collect();
        let on_the_way = each.iter().filter_map(|h| if let Have::Getting(pct) = h { Some(*pct) } else { None });
        let (n, pct) = on_the_way.fold((0, 0), |(n, sum), pct| (n + 1, sum + pct));
        // With one on its way and another not asked for, there's something to
        // download still.
        if n > 0 && !each.contains(&Have::No) {
            return Have::Getting(pct / n);
        }
        let failed = each.iter().find(|h| matches!(h, Have::Failed(_)));
        failed.or(each.iter().find(|h| **h == Have::No)).cloned().unwrap_or(Have::Here)
    }

    /// How much of `pick` isn't on this PC, in MB.
    pub fn missing_mb(&self, pick: Pick) -> u32 {
        pick.models().iter().filter(|m| self.model(**m) != Have::Here).map(|m| m.mb()).sum()
    }

    fn model(&self, model: Model) -> Have {
        #[cfg(test)]
        if let Some(have) = &self.pretend {
            return have[model as usize].clone();
        }
        // One a search or the Model Manager started counts too.
        let running = crate::ai_models::download_running(model.folder());
        match running.as_ref().or(self.started[model as usize].as_ref()) {
            Some(d) if !d.done() => Have::Getting(d.pct()),
            _ if model.file().is_some() => Have::Here,
            Some(d) if !d.ok() => Have::Failed(d.error().unwrap_or_else(|| "unknown".to_string())),
            _ => Have::No,
        }
    }

    /// Download what's missing of `pick`.
    pub fn start(&mut self, pick: Pick) {
        for &model in pick.models() {
            if matches!(self.model(model), Have::Here | Have::Getting(_)) {
                continue;
            }
            #[cfg(test)]
            if let Some(have) = &mut self.pretend {
                have[model as usize] = Have::Getting(0);
                continue;
            }
            self.started[model as usize] = crate::ai_models::start_model_download(model.folder());
        }
    }
}

// ---------------------------------------------------------------------------
// The button and the strip
// ---------------------------------------------------------------------------

enum Step {
    /// What's missing of the models is on its way; the search starts once
    /// it's here.
    Getting(Vec<(Model, DownloadHandle)>),
    Looking,
    Done,
    Failed(String),
}

/// Where a search is on show. It closes when that changes: another folder
/// opened, the other layout picked.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Place {
    pub folder: Option<PathBuf>,
    /// In the gallery, instead of the strip under the viewer.
    pub gallery: bool,
}

/// A search on show.
struct Search {
    image: PathBuf,
    pool: Vec<PathBuf>,
    place: Place,
    /// Not drawn yet: it's shown from its top.
    fresh: bool,
    pick: Pick,
    step: Step,
    /// How far it is with images it hadn't read before.
    read: Option<(usize, usize)>,
    /// The best so far, most alike first.
    found: Vec<(PathBuf, f32)>,
    notes: Option<Receiver<Note>>,
    cancel: Arc<AtomicBool>,
}

impl Drop for Search {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Search {
    fn failed(&self) -> bool {
        matches!(self.step, Step::Failed(_))
    }

    fn go(&mut self, mut readers: Vec<Reader>, ctx: &egui::Context) {
        let (tx, rx) = mpsc::channel();
        self.notes = Some(rx);
        self.step = Step::Looking;
        let (image, pool) = (self.image.clone(), self.pool.clone());
        let (cancel, ctx) = (self.cancel.clone(), ctx.clone());
        std::thread::spawn(move || {
            let tell = |n| {
                let _ = tx.send(n);
                ctx.request_repaint();
            };
            let why = search(&image, &pool, &mut readers, &cancel, &tell).err();
            tell(Note::Done(why));
        });
    }

    fn drain(&mut self) {
        while let Some(rx) = &self.notes {
            let note = match rx.try_recv() {
                Ok(n) => n,
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => Note::Done(Some("It stopped unexpectedly.".to_string())),
            };
            match note {
                Note::Read { done, of } => self.read = Some((done, of)),
                Note::Found(more) => {
                    self.found.extend(more.into_iter().filter(|(_, a)| *a >= ALIKE));
                    self.found.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    self.found.truncate(MOST);
                }
                Note::Done(why) => {
                    self.notes = None;
                    self.step = why.map_or(Step::Done, Step::Failed);
                }
            }
        }
    }
}

/// Searches the gallery's Back can lead back through.
const TRAIL: usize = 30;

/// Similar images: the search on show, if any, and every image read so far.
pub struct Similar {
    search: Option<Search>,
    /// In the gallery: the ones before it, each started from an image the one
    /// before had found.
    trail: Vec<Search>,
    /// The one picked in Settings.
    pick: Pick,
    known: AllKnown,
}

/// The images each model has read, in the order of [`Model::ALL`].
type AllKnown = [Arc<Mutex<Known>>; 2];

/// The models of `pick`, to search with. `None`: they aren't all on this PC.
fn readers(pick: Pick, known: &AllKnown) -> Option<Vec<Reader>> {
    pick.models().iter().map(|m| Some(Reader::new(*m, m.file()?, &known[*m as usize]))).collect()
}

impl Default for Similar {
    fn default() -> Self {
        let dir = dirs::data_dir().map(|d| d.join("Clarity TagFlow"));
        Similar::kept_in(dir.filter(|_| !cfg!(test)).as_deref())
    }
}

impl Similar {
    fn kept_in(dir: Option<&Path>) -> Self {
        let known = Model::ALL.map(|model| {
            let file = dir.map(|d| d.join(model.kept_as()));
            Arc::new(Mutex::new(Known { model, file, ..Default::default() }))
        });
        Similar { search: None, trail: Vec::new(), pick: Pick::default(), known }
    }

    /// A search that's done, for the tests that draw one.
    #[cfg(test)]
    pub fn stand_in(image: &Path, found: &[(&PathBuf, f32)], place: Place) -> Self {
        let mut similar = Similar::kept_in(None);
        similar.search = Some(Search {
            image: image.to_path_buf(),
            pool: found.iter().map(|(p, _)| p.to_path_buf()).collect(),
            place,
            fresh: true,
            pick: Pick::default(),
            step: Step::Done,
            read: None,
            found: found.iter().map(|(p, a)| (p.to_path_buf(), *a)).collect(),
            notes: None,
            cancel: Arc::default(),
        });
        similar
    }

    pub fn is_open(&self) -> bool {
        self.search.is_some()
    }

    pub fn close(&mut self) {
        self.search = None;
        self.trail.clear();
    }

    /// The search on show is about `image`.
    pub fn is_about(&self, image: &Path) -> bool {
        self.search.as_ref().is_some_and(|s| s.image == image)
    }

    /// The image it's about, then the ones found, most alike first, each with
    /// how alike it is.
    pub fn images(&self) -> impl Iterator<Item = (&PathBuf, f32)> {
        self.search.iter().flat_map(|s| std::iter::once((&s.image, 1.0)).chain(s.found.iter().map(|(p, a)| (p, *a))))
    }

    /// `path` has left the list (deleted, moved): the searches let go of it.
    pub fn forget(&mut self, path: &Path) {
        self.trail.retain(|s| s.image != path);
        if self.is_about(path) {
            self.search = self.trail.pop();
        }
        for s in self.search.iter_mut().chain(&mut self.trail) {
            s.found.retain(|(p, _)| p != path);
        }
    }

    /// The viewer's button was pressed with `image` on show: look for ones
    /// like it among `pool` (the browser's list) — or put the strip away, if
    /// it's about this image already.
    pub fn pressed(&mut self, image: &Path, pool: &[PathBuf], place: Place, ctx: &egui::Context) {
        if self.search.as_ref().is_some_and(|s| s.image == image && !s.failed()) {
            self.close();
        } else {
            self.find(image, pool, place, ctx);
        }
    }

    /// Look for images like `image` among `pool`, unless that's what is on
    /// show. In the gallery the search on show before is one Back away.
    pub fn find(&mut self, image: &Path, pool: &[PathBuf], place: Place, ctx: &egui::Context) {
        if self.is_about(image) && self.search.as_ref().is_some_and(|s| !s.failed()) {
            return;
        }
        if let Some(before) = self.search.take().filter(|s| place.gallery && s.image != image) {
            // One at a time: Back starts it again if it wasn't done.
            before.cancel.store(true, Ordering::Relaxed);
            self.trail.push(before);
            let over = self.trail.len().saturating_sub(TRAIL);
            self.trail.drain(..over);
        }
        let pool = pool.iter().filter(|p| crate::is_image(p)).cloned().collect();
        self.start(image.to_path_buf(), pool, place, ctx);
    }

    /// Back to the search before this one, or to the gallery.
    pub fn back(&mut self, ctx: &egui::Context) {
        self.search = self.trail.pop();
        if self.search.as_ref().is_some_and(|s| !matches!(s.step, Step::Done) || s.pick != self.pick) {
            self.again(ctx);
        }
    }

    /// The search on show, from its beginning.
    fn again(&mut self, ctx: &egui::Context) {
        let Some(s) = &mut self.search else { return };
        let (image, pool, place) = (s.image.clone(), std::mem::take(&mut s.pool), s.place.clone());
        self.start(image, pool, place, ctx);
    }

    /// There's another search for Back to lead to.
    pub fn has_trail(&self) -> bool {
        !self.trail.is_empty()
    }

    /// True the first time it's asked about a search.
    pub fn take_fresh(&mut self) -> bool {
        self.search.as_mut().is_some_and(|s| std::mem::take(&mut s.fresh))
    }

    fn start(&mut self, image: PathBuf, pool: Vec<PathBuf>, place: Place, ctx: &egui::Context) {
        // (Tests neither load a model nor download one.)
        let readers = readers(self.pick, &self.known).filter(|_| !cfg!(test));
        let step = if cfg!(test) || readers.is_some() {
            Step::Looking
        } else {
            let missing = self.pick.models().iter().filter(|m| m.file().is_none());
            let get = |m: &Model| Some((*m, crate::ai_models::start_model_download(m.folder())?));
            match missing.map(get).collect() {
                Some(downloads) => Step::Getting(downloads),
                None => Step::Failed("The model that compares images isn't available.".to_string()),
            }
        };
        let mut search = Search {
            image,
            pool,
            place,
            fresh: true,
            pick: self.pick,
            step,
            read: None,
            found: Vec::new(),
            notes: None,
            cancel: Arc::default(),
        };
        if let Some(readers) = readers {
            search.go(readers, ctx);
        }
        self.search = Some(search);
    }

    /// Every frame, before it's drawn: takes the search's news, and closes it
    /// when it was on show somewhere else than `place`. `pick` is what's
    /// picked in Settings: another one looks again.
    pub fn tick(&mut self, place: &Place, pick: Pick, ctx: &egui::Context) {
        self.pick = pick;
        if self.search.as_ref().is_some_and(|s| s.place != *place) {
            self.close();
        }
        if self.search.as_ref().is_some_and(|s| s.pick != pick) {
            self.again(ctx);
        }
        let Some(s) = &mut self.search else { return };
        s.drain();
        if let Step::Getting(downloads) = &s.step {
            let failed = downloads.iter().find(|(_, d)| d.done() && !d.ok());
            if failed.is_some() || downloads.iter().all(|(_, d)| d.done()) {
                match readers(s.pick, &self.known).filter(|_| failed.is_none()) {
                    Some(readers) => s.go(readers, ctx),
                    None => {
                        let why = failed.and_then(|(_, d)| d.error()).unwrap_or_else(|| "unknown".to_string());
                        s.step = Step::Failed(format!("Couldn't get the model: {why}"));
                    }
                }
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
        }
    }

    /// The strip under the viewer. `showing` is the image in the viewer; the
    /// image that was clicked, to show instead, comes back.
    pub fn strip(&mut self, ui: &mut egui::Ui, thumbs: &mut ImageCache, showing: &Path) -> Option<PathBuf> {
        let s = self.search.as_ref()?;
        let mut picked = None;
        let mut close = false;
        ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);
        ui.horizontal(|ui| {
            ui.set_min_height(28.0);
            ui.label(RichText::new("Similar images").color(TEXT()).font(crate::settings::bold(13.5)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                close = crate::settings::close_button(ui, "Close");
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| status_line(ui, s));
            });
        });
        ui.add_space(8.0);
        let now = ui.input(|i| i.time);
        // The wheel scrolls it sideways: there's no other way for it to go.
        ui.style_mut().always_scroll_the_only_direction = true;
        egui::ScrollArea::horizontal().id_salt(("similar_strip", &s.image)).auto_shrink([false, true]).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if tile(ui, thumbs, &s.image, None, showing == s.image, now) {
                    picked = Some(s.image.clone());
                }
                let (line, _) = ui.allocate_exact_size(egui::vec2(1.0, TILE_H), egui::Sense::hover());
                ui.painter().vline(
                    line.center().x,
                    line.shrink2(egui::vec2(0.0, 12.0)).y_range(),
                    egui::Stroke::new(1.0_f32, crate::settings::hairline()),
                );
                for (path, a) in &s.found {
                    if tile(ui, thumbs, path, Some(*a), showing == path, now) {
                        picked = Some(path.clone());
                    }
                }
            });
        });
        if close {
            self.close();
        }
        picked
    }

    /// The gallery's line over the images found: Back, what they are, and how
    /// the search is going. True when Back was clicked.
    pub fn heading(&self, ui: &mut egui::Ui) -> bool {
        let Some(s) = &self.search else { return false };
        let tip = if self.has_trail() { "Back to the images before" } else { "Back to the gallery" };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            let back = crate::settings::back_button(ui, tip);
            ui.label(RichText::new("Similar images").color(TEXT()).font(crate::settings::bold(15.0)));
            status_line(ui, s);
            back
        })
        .inner
    }
}

/// How the search is going, in the rest of a row.
fn status_line(ui: &mut egui::Ui, s: &Search) {
    let (text, bar) = status(s);
    ui.add(egui::Label::new(RichText::new(text).color(MUTED()).size(12.0)).truncate());
    if let Some(part) = bar {
        let w = ui.available_width().min(160.0);
        if w > 30.0 {
            ui.allocate_ui(egui::vec2(w, 4.0), |ui| {
                crate::scan::progress_bar(ui, part, egui::Id::new("similar_progress"));
            });
        }
    }
}

/// How tall the strip is: its heading, its tiles and room for the scroll bar.
pub const STRIP_H: f32 = 28.0 + 8.0 + TILE_H + 12.0;
const TILE_H: f32 = 104.0;

/// The text beside "Similar images", and a bar when there's something to wait
/// for (`Some(None)`: no telling how long).
fn status(s: &Search) -> (String, Option<Option<f32>>) {
    let n = s.found.len();
    match &s.step {
        Step::Getting(downloads) => {
            let pct = downloads.iter().map(|(_, d)| d.pct()).sum::<u32>() / downloads.len().max(1) as u32;
            let names = downloads.iter().map(|(m, _)| m.name()).collect::<Vec<_>>().join(" and ");
            let mb: u32 = downloads.iter().map(|(m, _)| m.mb()).sum();
            let what = if downloads.len() > 1 { "models that compare" } else { "model that compares" };
            (
                format!("Getting the {what} images, {names} ({mb} MB, just this once): {pct}%"),
                Some(Some(pct as f32 / 100.0)),
            )
        }
        Step::Looking => match s.read {
            Some((done, of)) => (format!("Looking through the folder: {done} of {of}"), Some(Some(done as f32 / of.max(1) as f32))),
            None => ("Looking\u{2026}".to_string(), Some(None)),
        },
        Step::Failed(why) => (why.clone(), None),
        Step::Done if s.pool.len() < 2 => ("There's nothing else here to compare it with.".to_string(), None),
        Step::Done if n == 0 => ("Nothing here looks like this one.".to_string(), None),
        Step::Done if n == MOST => (format!("The {MOST} closest, most alike first"), None),
        Step::Done => (format!("{n} found, most alike first"), None),
    }
}

/// How alike in words: "97%". Only the very same picture is 100%.
pub fn percent(a: f32) -> String {
    let p = if a >= 0.9995 { 100.0 } else { (a * 100.0).floor().min(99.0) };
    format!("{p:.0}%")
}

/// One image in the strip, as wide as its shape makes it. True when clicked.
fn tile(ui: &mut egui::Ui, thumbs: &mut ImageCache, path: &Path, a: Option<f32>, on_show: bool, now: f64) -> bool {
    // Its shape once it has been read: square until then.
    let shape = thumbs.aspect(path).filter(|h| *h > 0.0).map_or(1.0, |h| (1.0 / h).clamp(0.55, 1.8));
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(TILE_H * shape, TILE_H), egui::Sense::click());
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, name.as_ref()));
    if ui.is_rect_visible(rect) {
        let radius = 10.0;
        match thumbs.request(path, now) {
            Cached::Ready(tex) | Cached::Animated(tex) => {
                // Fill the tile, cutting off what sticks out.
                let size = tex.size_vec2();
                let scale = (rect.width() / size.x).max(rect.height() / size.y);
                let seen = rect.size() / (size * scale);
                let uv = egui::Rect::from_center_size(egui::pos2(0.5, 0.5), seen);
                egui::Image::from_texture(&tex).uv(uv).corner_radius(radius).paint_at(ui, rect);
            }
            Cached::Loading => {
                ui.painter().rect_filled(rect, radius, TEXT().gamma_multiply(0.06));
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(60));
            }
            Cached::Failed => {
                ui.painter().rect_filled(rect, radius, TEXT().gamma_multiply(0.06));
                egui::Image::new(egui::include_image!("../icons/image.svg"))
                    .tint(crate::theme::icon_tint(MUTED()))
                    .paint_at(ui, egui::Rect::from_center_size(rect.center(), egui::vec2(24.0, 24.0)));
            }
        }
        // How alike, over the picture: white on dark whatever the theme.
        let label = a.map_or("This one".to_string(), percent);
        let label = ui.painter().layout_no_wrap(label, crate::settings::bold(11.0), Color32::WHITE);
        let badge = egui::Rect::from_min_size(
            rect.left_bottom() + egui::vec2(6.0, -6.0 - 18.0),
            egui::vec2(label.size().x + 14.0, 18.0),
        );
        ui.painter().rect_filled(badge, 9.0, Color32::from_black_alpha(165));
        ui.painter().galley(badge.center() - label.size() / 2.0, label, Color32::WHITE);
        if on_show || resp.hovered() || resp.has_focus() {
            let ring = if on_show { crate::theme::selection_outline() } else { TEXT().gamma_multiply(0.5) };
            ui.painter().rect_stroke(rect, radius, egui::Stroke::new(2.0_f32, ring), egui::StrokeKind::Inside);
        }
    }
    resp.on_hover_text(name).on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}

/// From an image's corner to the middle of the button in it.
pub const BUTTON_IN: f32 = 28.0;

/// Where the button goes: the bottom left corner of the image, of which
/// `seen` is what shows in `viewport`.
pub fn corner(seen: egui::Rect, viewport: egui::Rect) -> egui::Pos2 {
    let at = seen.left_bottom() + egui::vec2(BUTTON_IN, -BUTTON_IN);
    // Whole in the viewport, on a sliver of an image too. (Not `clamp`, which
    // panics in a viewport smaller than the button.)
    egui::pos2(
        at.x.min(viewport.right() - BUTTON_IN).max(viewport.left() + BUTTON_IN),
        at.y.max(viewport.top() + BUTTON_IN).min(viewport.bottom() - BUTTON_IN),
    )
}

/// The round button on an image, around `at`; `lit` while the strip is about
/// the image on show. True when clicked.
pub fn button(ui: &mut egui::Ui, at: egui::Pos2, lit: bool) -> bool {
    let tip = if lit { "Close similar images" } else { "Find similar images in this folder" };
    round_button(ui, at, "similar_button", egui::include_image!("../icons/image_search.svg"), lit, tip)
}

/// A round button on a picture, around `at`; `lit` while what it opens is
/// open. True when clicked.
pub fn round_button(
    ui: &mut egui::Ui,
    at: egui::Pos2,
    id: &str,
    icon: egui::ImageSource<'_>,
    lit: bool,
    tip: &str,
) -> bool {
    let rect = egui::Rect::from_center_size(at, egui::vec2(36.0, 36.0));
    let resp = ui.interact(rect, ui.id().with(id), egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, tip));
    let hot = resp.hovered() || resp.has_focus();
    // It sits on a picture: dark glass and a white icon, in every theme.
    let fill = if lit { crate::theme::selection_outline() } else { Color32::from_black_alpha(if hot { 200 } else { 140 }) };
    ui.painter().circle(rect.center(), 18.0, fill, egui::Stroke::new(1.0_f32, Color32::from_white_alpha(if hot { 90 } else { 40 })));
    egui::Image::new(icon)
        .tint(Color32::WHITE)
        .paint_at(ui, egui::Rect::from_center_size(rect.center(), egui::vec2(20.0, 20.0)));
    resp.on_hover_text(tip).on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("clarity_similar_test_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Under the viewer, with `folder` open.
    fn here(folder: &Path) -> Place {
        Place { folder: Some(folder.to_path_buf()), gallery: false }
    }

    /// Numbers pointing along `at`, leaning towards `at + 1` by `lean`.
    fn look(at: usize, lean: f32) -> Look {
        let mut v = vec![0.0; Model::Clip.dim()];
        v[at] = 1.0;
        v[at + 1] = lean;
        pack(&v)
    }

    /// A model that isn't there to be loaded, with what `similar` knows by it.
    fn unopened(model: Model, similar: &Similar) -> Reader {
        Reader::new(model, "no such model.onnx".into(), &similar.known[model as usize])
    }

    /// For the search to end.
    fn wait(s: &mut Search) {
        let since = std::time::Instant::now();
        while s.notes.is_some() && since.elapsed().as_secs() < 20 {
            s.drain();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    #[test]
    fn the_button_is_in_the_images_corner() {
        let rect = |x0, y0, x1, y1| egui::Rect::from_min_max(egui::pos2(x0, y0), egui::pos2(x1, y1));
        let viewport = rect(100.0, 0.0, 700.0, 500.0);
        // A tall image, with room beside it; a wide one, with room under it.
        assert_eq!(corner(rect(300.0, 0.0, 500.0, 500.0), viewport), egui::pos2(328.0, 472.0));
        assert_eq!(corner(rect(100.0, 150.0, 700.0, 350.0), viewport), egui::pos2(128.0, 322.0));
        assert_eq!(corner(viewport, viewport), egui::pos2(128.0, 472.0), "zoomed in");
        assert_eq!(corner(rect(690.0, 0.0, 700.0, 10.0), viewport), egui::pos2(672.0, 28.0), "a sliver");
        let tiny = rect(100.0, 0.0, 120.0, 20.0);
        assert!(corner(tiny, tiny).is_finite(), "smaller than the button");
    }

    #[test]
    fn alike_is_the_angle_between_them() {
        assert!((alike(&look(0, 0.0), &look(0, 0.0)) - 1.0).abs() < 1e-3);
        assert!(alike(&look(0, 0.0), &look(5, 0.0)).abs() < 1e-3);
        // 45° apart, however long they were.
        assert!((alike(&look(0, 0.0), &look(0, 1.0)) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);
        assert_eq!(pack(&[0.0; 4]).as_ref(), [0; 4], "nothing to point with");
        assert_eq!((percent(1.0), percent(0.9994), percent(0.756)), ("100%".into(), "99%".into(), "75%".into()));
    }

    /// Both models' numbers read the same: what's just similar, and the same
    /// picture, are where the other has them.
    #[test]
    fn both_models_are_on_one_scale() {
        let near = |a: f32, b: f32| (a - b).abs() < 1e-4;
        for a in [0.0, 0.5, 0.72, 0.9, 1.0] {
            assert!(near(Model::Clip.score(a), a));
        }
        let dino = |a| Model::DinoV2.score(a);
        assert!(near(dino(1.0), 1.0) && near(dino(0.2), ALIKE) && near(dino(0.6), 0.86));
        assert!(dino(0.19) < ALIKE && dino(-0.1) > 0.0);
    }

    /// Picking something else looks again, in the search on show and in the
    /// ones Back leads to; each model keeps its own numbers.
    #[test]
    fn picking_another_model_looks_again() {
        let ctx = egui::Context::default();
        let (a, b): (PathBuf, PathBuf) = ("/p/a.png".into(), "/p/b.png".into());
        let place = Place { folder: None, gallery: true };
        let mut similar = Similar::stand_in(&a, &[(&b, 0.9)], place.clone());
        similar.find(&b, &[a.clone(), b.clone()], place.clone(), &ctx);
        for pick in [Pick::DinoV2, Pick::Both] {
            similar.search.as_mut().unwrap().step = Step::Done;
            similar.tick(&place, pick, &ctx);
            let s = similar.search.as_ref().unwrap();
            assert!(s.image == b && s.pick == pick && s.pool.len() == 2 && matches!(s.step, Step::Looking));
        }
        similar.back(&ctx);
        let s = similar.search.as_ref().unwrap();
        assert!(s.image == a && s.pick == Pick::Both && s.found.is_empty());
        for model in Model::ALL {
            assert_eq!(similar.known[model as usize].lock().unwrap().model, model);
        }

        // What's kept on disk goes by the model too.
        let dir = scratch("models");
        for model in Model::ALL {
            let file = dir.join(model.kept_as());
            let mut known = Known { model, file: Some(file), loaded: true, ..Default::default() };
            let image = dir.join("a.png");
            std::fs::write(&image, "a").unwrap();
            let look: Look = (0..model.dim()).map(|i| i as i16).collect();
            known.looks.insert(image.clone(), (stamp(&image), look.clone()));
            known.save(&[]).unwrap();
            let mut again = Known { model, file: known.file.clone(), ..Default::default() };
            again.load();
            assert_eq!(again.of(&image, stamp(&image)), Some(look), "{}", model.name());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Looks are kept from one run to the next, each for as long as its file
    /// stays as it was, and a damaged file is only a fresh start.
    #[test]
    fn looks_are_kept_until_the_file_changes() {
        let dir = scratch("kept");
        let file = dir.join("data/similar_images.bin");
        let (a, b) = (dir.join("a é.png"), dir.join("b.png"));
        std::fs::write(&a, "a").unwrap();
        std::fs::write(&b, "b").unwrap();
        let zipped = dir.join("locked.zip").join("secret.png");
        let mut known = Known { file: Some(file.clone()), loaded: true, ..Default::default() };
        known.looks.insert(a.clone(), (stamp(&a), look(0, 0.0)));
        known.looks.insert(b.clone(), (stamp(&b), look(1, 0.5)));
        known.looks.insert(zipped.clone(), (None, look(2, 0.0)));
        known.save(std::slice::from_ref(&b)).unwrap();

        let kept = std::fs::read(&file).unwrap();
        assert!(!kept.windows(6).any(|w| w == b"secret"), "nothing of a zip on disk");
        assert_eq!(parse(&kept, Model::Clip.dim()).unwrap()[0].0, b, "the ones just looked through come first");
        let mut again = Known { file: Some(file.clone()), ..Default::default() };
        again.load();
        let of = |path: &Path| again.of(path, stamp(path));
        assert_eq!((of(&a), of(&b)), (Some(look(0, 0.0)), Some(look(1, 0.5))));
        assert_eq!((again.looks.len(), of(&zipped)), (2, None));
        // Another picture under the same name.
        std::fs::write(&a, "another").unwrap();
        assert_eq!(of(&a), None);

        for damaged in [&kept[..kept.len() - 3], b"something else", b""] {
            std::fs::write(&file, damaged).unwrap();
            let mut fresh = Known { file: Some(file.clone()), ..Default::default() };
            fresh.load();
            assert!(fresh.looks.is_empty());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// With everything read before, a search needs neither the model nor the
    /// pictures, and what comes of it is in order, without the unalike.
    #[test]
    fn known_images_are_compared_without_the_model() {
        let dir = scratch("known");
        let names = ["me.png", "far.png", "near.png", "nearest.png"];
        let looks = [look(0, 0.0), look(9, 0.0), look(0, 0.6), look(0, 0.1)];
        let paths: Vec<PathBuf> = names.iter().map(|n| dir.join(n)).collect();
        let mut similar = Similar::kept_in(None);
        for (p, l) in paths.iter().zip(looks) {
            std::fs::write(p, "x").unwrap();
            similar.known[Model::Clip as usize].lock().unwrap().looks.insert(p.clone(), (stamp(p), l));
        }
        let ctx = egui::Context::default();
        let mut s = Search {
            image: paths[0].clone(),
            pool: paths.clone(),
            place: here(&dir),
            fresh: false,
            pick: Pick::Clip,
            step: Step::Looking,
            read: None,
            found: vec![],
            notes: None,
            cancel: Arc::default(),
        };
        s.go(vec![unopened(Model::Clip, &similar)], &ctx);
        wait(&mut s);
        assert!(matches!(s.step, Step::Done));
        let found: Vec<&PathBuf> = s.found.iter().map(|(p, _)| p).collect();
        assert_eq!(found, [&paths[3], &paths[2]]);
        assert_eq!(status(&s).0, "2 found, most alike first");

        // One deleted leaves it; with its own image deleted, or another folder
        // opened, the strip goes.
        similar.search = Some(s);
        similar.forget(&paths[2]);
        assert_eq!(similar.search.as_ref().unwrap().found.len(), 1);
        similar.tick(&here(&dir), Pick::Clip, &ctx);
        assert!(similar.is_about(&paths[0]));
        similar.tick(&here(Path::new("elsewhere")), Pick::Clip, &ctx);
        assert!(!similar.is_open());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Both models together: as alike as they find two images on average, and
    /// only once each has read them. One they don't agree on comes after one
    /// they do.
    #[test]
    fn both_together_is_the_average() {
        let dir = scratch("both");
        let [me, agreed, split, half] = ["me.png", "agreed.png", "split.png", "half.png"].map(|n| dir.join(n));
        let mut similar = Similar::kept_in(None);
        let turned = |model: Model, a: f32| -> Look {
            let mut v = vec![0.0; model.dim()];
            (v[0], v[1]) = (a, (1.0 - a * a).sqrt());
            pack(&v)
        };
        // How alike the image on show CLIP finds them, and DINOv2.
        for (path, clip, dino) in
            [(&me, 1.0, Some(1.0)), (&agreed, 0.9, Some(0.8)), (&split, 0.95, Some(0.4)), (&half, 1.0, None)]
        {
            std::fs::write(path, "not a picture").unwrap();
            for (model, a) in [(Model::Clip, Some(clip)), (Model::DinoV2, dino)] {
                if let Some(a) = a {
                    let mut known = similar.known[model as usize].lock().unwrap();
                    known.looks.insert(path.clone(), (stamp(path), turned(model, a)));
                }
            }
        }
        let ctx = egui::Context::default();
        let pool = [&me, &agreed, &split, &half].map(PathBuf::clone);
        similar.pick = Pick::Both;
        similar.find(&me, &pool, here(&dir), &ctx);
        let by = Model::ALL.map(|m| unopened(m, &similar)).into();
        let s = similar.search.as_mut().unwrap();
        s.go(by, &ctx);
        wait(s);
        assert!(matches!(s.step, Step::Done), "{}", status(s).0);
        let average = |clip: f32, dino: f32| (clip + Model::DinoV2.score(dino)) / 2.0;
        let paths: Vec<&PathBuf> = s.found.iter().map(|(p, _)| p).collect();
        assert_eq!(paths, [&agreed, &split], "the last one can't be read, and CLIP alone doesn't count");
        for ((_, a), want) in s.found.iter().zip([average(0.9, 0.8), average(0.95, 0.4)]) {
            assert!((a - want).abs() < 1e-3, "{a} {want}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// How the two models stand together, and what's left to download.
    #[test]
    fn both_are_here_once_each_is() {
        let failed = || Have::Failed("no connection".into());
        for (clip, dino, both, missing) in [
            (Have::Here, Have::Here, Have::Here, 0),
            (Have::Here, Have::No, Have::No, 347),
            (Have::No, Have::No, Have::No, 699),
            (Have::Here, Have::Getting(40), Have::Getting(40), 347),
            (Have::Getting(20), Have::Getting(40), Have::Getting(30), 699),
            // The other one can still be asked for.
            (Have::Getting(20), Have::No, Have::No, 699),
            (Have::Getting(20), failed(), Have::Getting(20), 699),
            (Have::Here, failed(), failed(), 347),
            (failed(), Have::No, failed(), 699),
        ] {
            let mut d = Downloads { pretend: Some([clip.clone(), dino.clone()]), ..Default::default() };
            assert_eq!((d.have(Pick::Clip), d.have(Pick::DinoV2)), (clip.clone(), dino.clone()));
            assert_eq!((d.have(Pick::Both), d.missing_mb(Pick::Both)), (both, missing), "{clip:?} {dino:?}");
            // Only what's missing and not on its way is started.
            d.start(Pick::Both);
            let started = |h: Have| if matches!(h, Have::Here | Have::Getting(_)) { h } else { Have::Getting(0) };
            assert_eq!(d.pretend, Some([started(clip), started(dino)]));
        }
        // What's picked is kept under these names.
        let names = Pick::ALL.map(|p| serde_json::to_value(p).unwrap());
        assert_eq!(names, ["Clip", "DinoV2", "Both"]);
    }

    /// In the gallery a search started from an image another one found leads
    /// back to that one, as it was; under the viewer it takes its place.
    #[test]
    fn back_leads_through_the_searches() {
        let ctx = egui::Context::default();
        let [a, b, c] = ["/p/a.png", "/p/b.png", "/p/c.png"].map(PathBuf::from);
        let pool = [a.clone(), b.clone(), c.clone()];
        let gallery = Place { folder: None, gallery: true };
        let about = |s: &Similar| s.images().next().map(|(p, _)| p.clone());
        let mut similar = Similar::stand_in(&a, &[(&b, 0.9), (&c, 0.8)], gallery.clone());
        assert!(similar.take_fresh() && !similar.take_fresh());

        // The one it's about already: nothing to do.
        similar.find(&a, &pool, gallery.clone(), &ctx);
        assert!(!similar.has_trail());
        similar.search = {
            similar.find(&b, &pool, gallery.clone(), &ctx);
            assert!(similar.has_trail() && similar.is_about(&b));
            Similar::stand_in(&b, &[(&a, 0.9), (&c, 0.7)], gallery.clone()).search.take()
        };
        similar.back(&ctx);
        let shown: Vec<PathBuf> = similar.images().map(|(p, _)| p.clone()).collect();
        assert_eq!(shown, pool, "as it was");
        assert!(!similar.take_fresh(), "and where it was scrolled to");
        similar.back(&ctx);
        assert!(!similar.is_open());

        // A search left before it was done starts again.
        let mut similar = Similar::stand_in(&a, &[(&b, 0.9)], gallery.clone());
        similar.search.as_mut().unwrap().step = Step::Looking;
        let left = similar.search.as_ref().unwrap().cancel.clone();
        similar.find(&b, &pool, gallery.clone(), &ctx);
        assert!(left.load(Ordering::Relaxed), "one search at a time");
        similar.back(&ctx);
        assert_eq!((about(&similar), similar.images().count()), (Some(a.clone()), 1));

        // An image that's gone is gone from all of them, searches about it too.
        let mut similar = Similar::stand_in(&a, &[(&b, 0.9), (&c, 0.8)], gallery.clone());
        similar.find(&b, &pool, gallery.clone(), &ctx);
        similar.find(&c, &pool, gallery.clone(), &ctx);
        similar.forget(&c);
        assert!(similar.is_about(&b) && similar.has_trail());
        similar.forget(&b);
        assert_eq!((about(&similar), similar.images().count(), similar.has_trail()), (Some(a.clone()), 1, false));

        // The other layout, or no gallery to begin with.
        similar.tick(&Place { gallery: false, ..gallery }, Pick::Clip, &ctx);
        assert!(!similar.is_open());
        let mut similar = Similar::stand_in(&a, &[(&b, 0.9)], Place::default());
        similar.pressed(&b, &pool, Place::default(), &ctx);
        assert!(similar.is_about(&b) && !similar.has_trail());
    }

    /// The model on its way, and one that didn't make it: the strip says so,
    /// and the next press tries again instead of closing it.
    #[test]
    fn getting_the_model() {
        let ctx = egui::Context::default();
        let mut similar = Similar::kept_in(None);
        similar.search = Some(Search {
            image: "/p/me.png".into(),
            pool: vec![],
            place: Place::default(),
            fresh: false,
            pick: Pick::Clip,
            step: Step::Getting(vec![(Model::Clip, DownloadHandle::stand_in(40, None))]),
            read: None,
            found: vec![],
            notes: None,
            cancel: Arc::default(),
        });
        similar.tick(&Place::default(), Pick::Clip, &ctx);
        let s = similar.search.as_mut().unwrap();
        assert_eq!(
            status(s).0,
            "Getting the model that compares images, CLIP (352 MB, just this once): 40%"
        );
        assert_eq!(status(s).1, Some(Some(0.4)));
        // Both of them, one further than the other.
        let two = |other| vec![(Model::Clip, DownloadHandle::stand_in(40, None)), (Model::DinoV2, other)];
        s.step = Step::Getting(two(DownloadHandle::stand_in(20, None)));
        assert_eq!(
            status(s),
            (
                "Getting the models that compare images, CLIP and DINOv2 (699 MB, just this once): 30%".to_string(),
                Some(Some(0.3))
            )
        );
        // One that failed is enough to say so.
        s.step = Step::Getting(two(DownloadHandle::stand_in(20, Some("no connection"))));
        similar.tick(&Place::default(), Pick::Clip, &ctx);
        let s = similar.search.as_ref().unwrap();
        assert_eq!(status(s).0, "Couldn't get the model: no connection");
        assert!(s.notes.is_none());
    }

    /// The strip and the button drawn: a click on an image picks it, a click
    /// on the × closes the strip, and what it says fits.
    #[test]
    fn the_strip_and_the_button() {
        use crate::slider::rig::Rig;
        struct Scene {
            fonts: bool,
            similar: Similar,
            thumbs: ImageCache,
            picked: Option<PathBuf>,
            pressed: bool,
        }
        fn scene(ui: &mut egui::Ui, s: &mut Scene) {
            if !s.fonts {
                let mut fonts = egui::FontDefinitions::default();
                let plain = fonts.families[&egui::FontFamily::Proportional].clone();
                fonts.families.insert(egui::FontFamily::Name("bold".into()), plain);
                ui.ctx().set_fonts(fonts);
                s.fonts = true;
                return;
            }
            s.pressed |= button(ui, egui::pos2(BUTTON_IN, BUTTON_IN), false);
            let strip = egui::Rect::from_min_size(egui::pos2(0.0, 190.0), egui::vec2(640.0, STRIP_H));
            ui.scope_builder(egui::UiBuilder::new().max_rect(strip), |ui| {
                if let Some(p) = s.similar.strip(ui, &mut s.thumbs, Path::new("/p/me.png")) {
                    s.picked = Some(p);
                }
            });
        }
        let mut similar = Similar::kept_in(None);
        similar.search = Some(Search {
            image: "/p/me.png".into(),
            pool: vec![],
            place: Place::default(),
            fresh: false,
            pick: Pick::Clip,
            step: Step::Looking,
            read: Some((32, 900)),
            found: (0..30).map(|i| (PathBuf::from(format!("/p/{i}.png")), 0.98 - i as f32 / 200.0)).collect(),
            notes: None,
            cancel: Arc::default(),
        });
        let state =
            Scene { fonts: false, similar, thumbs: ImageCache::new(128, 40, false, 2), picked: None, pressed: false };
        let mut rig = Rig::new(state, scene);
        rig.idle();
        assert_eq!(rig.texts("Similar images").len(), 1);
        assert_eq!(rig.texts("Looking through the folder: 32 of 900").len(), 1);
        assert_eq!(rig.texts("This one").len(), 1);
        rig.click(rig.texts("97%")[0].center());
        assert_eq!(rig.state.picked.take(), Some("/p/1.png".into()));
        rig.idle();
        rig.click(egui::pos2(28.0, 28.0));
        assert!(rig.state.pressed);
        assert!(rig.state.picked.is_none() && rig.state.similar.is_open());
        rig.idle();
        rig.click(egui::pos2(640.0 - 14.0, 190.0 + 14.0));
        assert!(!rig.state.similar.is_open());
    }

    /// The real models on the pictures under `SIMILAR_DIR`: the best matches
    /// of a few of them, as numbers and as a sheet to look at. `SIMILAR_CLIP`
    /// and `SIMILAR_DINOV2` are the models' files: one of them, or both.
    #[test]
    #[ignore = "needs a model at SIMILAR_CLIP or SIMILAR_DINOV2"]
    fn real_pictures() {
        let similar = Similar::kept_in(None);
        let files = [(Model::Clip, "SIMILAR_CLIP"), (Model::DinoV2, "SIMILAR_DINOV2")];
        let mut by: Vec<Reader> = files
            .into_iter()
            .filter_map(|(m, var)| Some(Reader::new(m, std::env::var_os(var)?.into(), &similar.known[m as usize])))
            .collect();
        assert!(!by.is_empty(), "SIMILAR_CLIP or SIMILAR_DINOV2");
        let root = PathBuf::from(std::env::var("SIMILAR_DIR").expect("SIMILAR_DIR"));
        let sheet = PathBuf::from(std::env::var("SIMILAR_SHEET").expect("SIMILAR_SHEET"));
        let mut pool: Vec<PathBuf> =
            crate::scan::gather_files(&root).into_iter().filter(|p| crate::is_image(p)).collect();
        pool.sort();
        let began = std::time::Instant::now();
        search(&pool[0], &pool, &mut by, &AtomicBool::new(false), &|_| {}).unwrap();
        let took = began.elapsed();
        let all = pool.len();
        let pool: Vec<Seen> =
            pool.iter().map(|p| Seen::by(&by, p)).filter(|seen| !seen.looks.contains(&None)).collect();
        println!("{} of {all} images read in {took:.1?}", pool.len());

        let asked: Vec<&Seen> = pool.iter().step_by((pool.len() / 9).max(1)).take(9).collect();
        let (cell, across) = (150u32, 9u32);
        let mut out = image::RgbImage::from_pixel(cell * across, cell * asked.len() as u32, image::Rgb([40, 40, 40]));
        for (row, me) in asked.iter().enumerate() {
            let mut best: Vec<(f32, &PathBuf)> = pool
                .iter()
                .filter(|p| p.path != me.path)
                .map(|p| (p.alike(me, &by).unwrap(), &p.path))
                .collect();
            best.sort_by(|a, b| b.0.total_cmp(&a.0));
            let similar = best.iter().filter(|b| b.0 >= ALIKE).count();
            let scores: Vec<String> = best.iter().take(8).map(|b| format!("{:.2}", b.0)).collect();
            let middle = best[best.len() / 2].0;
            println!(
                "{}: {} … middle {middle:.2}, {similar} similar",
                me.path.strip_prefix(&root).unwrap().display(),
                scores.join(" ")
            );
            for (col, p) in std::iter::once(&me.path).chain(best.iter().map(|b| b.1)).take(across as usize).enumerate() {
                if let Some(img) = crate::image_cache::decode_small(p, cell - 6) {
                    image::imageops::overlay(&mut out, &img, i64::from(col as u32 * cell + 3), i64::from(row as u32 * cell + 3));
                }
            }
        }
        out.save(sheet).unwrap();
    }
}
