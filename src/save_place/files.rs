//! The file work behind moving the app's folder: making one folder the same as
//! another, deleting one, and the link left where the folder was.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, FileTimes};
use std::io::{self, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, SystemTime};

/// What a file counts for in the progress besides its bytes: a hundred
/// thousand tiny files take their time too.
const PER_FILE: u64 = 64 * 1024;
/// Files from here on are copied one at a time, the smaller ones several at
/// once (more than one big one at a time only slows a hard drive down).
const BIG: u64 = 8 * 1024 * 1024;
/// Files from here on are known to be on the drive before they count as copied.
const SURE: u64 = 1024 * 1024;
const AT_ONCE: usize = 4;

/// How far a copy (or a removal) is, for the screen to read while it runs.
#[derive(Default)]
pub struct Progress {
    stop: AtomicBool,
    pub bytes: AtomicU64,
    pub all_bytes: AtomicU64,
    files: AtomicU64,
    all_files: AtomicU64,
    /// The bytes this run copied itself, for how long the rest takes.
    pub copied: AtomicU64,
    /// The copying is over, and the old folder goes.
    pub cleaning: AtomicBool,
}

impl Progress {
    /// Stop as soon as that's possible.
    pub fn stop(&self) {
        self.stop.store(true, Relaxed);
    }

    fn stopped(&self) -> bool {
        self.stop.load(Relaxed)
    }

    /// From 0 to 1.
    pub fn part(&self) -> f32 {
        let of = |bytes: &AtomicU64, files: &AtomicU64| (bytes.load(Relaxed) + files.load(Relaxed) * PER_FILE) as f64;
        let all = of(&self.all_bytes, &self.all_files);
        if all > 0.0 { (of(&self.bytes, &self.files) / all).clamp(0.0, 1.0) as f32 } else { 0.0 }
    }

    fn start(&self, files: &[(PathBuf, Meta)]) {
        self.bytes.store(0, Relaxed);
        self.files.store(0, Relaxed);
        self.all_files.store(files.len() as u64, Relaxed);
        self.all_bytes.store(files.iter().map(|(_, m)| m.size).sum(), Relaxed);
    }

    /// A file is done, `counted` of its bytes already in.
    fn file_done(&self, size: u64, counted: u64) {
        if size >= counted {
            self.bytes.fetch_add(size - counted, Relaxed);
        } else {
            self.bytes.fetch_sub(counted - size, Relaxed);
        }
        self.files.fetch_add(1, Relaxed);
    }
}

/// Why a piece of work ended early.
#[derive(Debug, PartialEq)]
pub enum Stop {
    Cancelled,
    Failed(String),
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Meta {
    size: u64,
    modified: SystemTime,
}

impl Meta {
    fn of(m: &fs::Metadata) -> Meta {
        Meta { size: m.len(), modified: m.modified().unwrap_or(SystemTime::UNIX_EPOCH) }
    }

    /// `there`, the copy, still is this file. Its time can be a rounded one:
    /// USB sticks (FAT, exFAT) keep times to 2 seconds or 10 ms.
    fn same(&self, there: &Meta) -> bool {
        if self.size != there.size {
            return false;
        }
        let apart = match self.modified.duration_since(there.modified) {
            Ok(d) => d,
            Err(e) => e.duration(),
        };
        let rounded = there
            .modified
            .duration_since(SystemTime::UNIX_EPOCH)
            .is_ok_and(|t| t.subsec_nanos() % 10_000_000 == 0);
        apart.is_zero() || (rounded && apart <= Duration::from_secs(2))
    }
}

/// All that's in a folder, by its path from there. A folder comes before what
/// is in it.
#[derive(Default)]
struct Listing {
    dirs: Vec<PathBuf>,
    files: Vec<(PathBuf, Meta)>,
    /// Links, and what they lead to.
    links: Vec<(PathBuf, PathBuf)>,
}

fn list(root: &Path, progress: &Progress) -> Result<Listing, Stop> {
    let mut found = Listing::default();
    let mut to_read = vec![PathBuf::new()];
    while let Some(dir) = to_read.pop() {
        if progress.stopped() {
            return Err(Stop::Cancelled);
        }
        let read = fs::read_dir(root.join(&dir)).and_then(Iterator::collect::<io::Result<Vec<_>>>);
        let entries = match read {
            Ok(entries) => entries,
            // Deleted since its name was read.
            Err(e) if e.kind() == ErrorKind::NotFound && dir != Path::new("") => continue,
            Err(e) => return Err(Stop::Failed(format!("Couldn't read {}: {e}", root.join(&dir).display()))),
        };
        for entry in entries {
            let rel = dir.join(entry.file_name());
            // (Neither of these follows a link.)
            let (Ok(kind), Ok(meta)) = (entry.file_type(), entry.metadata()) else { continue };
            if kind.is_symlink() {
                match fs::metadata(entry.path()) {
                    // Making a link to a file takes special rights on Windows:
                    // the file itself goes along instead.
                    Ok(m) if cfg!(windows) && m.is_file() => found.files.push((rel, Meta::of(&m))),
                    Err(_) if cfg!(windows) => {}
                    _ => {
                        if let Ok(to) = fs::read_link(entry.path()) {
                            found.links.push((rel, to));
                        }
                    }
                }
            } else if kind.is_dir() {
                to_read.push(rel.clone());
                found.dirs.push(rel);
            } else {
                found.files.push((rel, Meta::of(&meta)));
            }
        }
    }
    Ok(found)
}

/// The bytes in `root`, and those of its biggest file.
pub fn size(root: &Path) -> (u64, u64) {
    let sizes = || list(root, &Progress::default()).map(|l| l.files.into_iter().map(|(_, m)| m.size)).ok();
    sizes().map_or((0, 0), |sizes| sizes.fold((0, 0), |(all, biggest), size| (all + size, size.max(biggest))))
}

/// Make `to` the same as `from`: what's missing or different is copied, and
/// what isn't in `from` (any more) goes. A copy that was cut short carries on.
///
/// `last` is for when nothing uses `from` any more: every file has to make it,
/// and those changed since that time are copied whatever they look like.
/// Before, a file that's in use just waits for that.
pub fn sync(from: &Path, to: &Path, last: Option<SystemTime>, progress: &Progress) -> Result<(), Stop> {
    let there = list(from, progress)?;
    fs::create_dir_all(to).map_err(|e| Stop::Failed(format!("Couldn't make {}: {e}", to.display())))?;
    let here = list(to, progress)?;
    progress.start(&there.files);

    // What a link inside the folder leads to moves along with it.
    let leads = |target: &Path| match target.strip_prefix(from) {
        Ok(inside) => to.join(inside),
        Err(_) => target.to_path_buf(),
    };
    let failed = |rel: &Path, e: &io::Error| {
        Stop::Failed(match e.kind() {
            ErrorKind::StorageFull => "That drive is full.".to_string(),
            _ => format!("Couldn't copy {}: {e}", rel.display()),
        })
    };
    let files: HashSet<&Path> = there.files.iter().map(|(rel, _)| rel.as_path()).collect();
    let dirs: HashSet<&Path> = there.dirs.iter().map(PathBuf::as_path).collect();
    for (rel, _) in here.files.iter().filter(|(rel, _)| !files.contains(rel.as_path())) {
        delete(&to.join(rel)).map_err(|e| failed(rel, &e))?;
    }
    for (rel, target) in &here.links {
        if !there.links.iter().any(|(r, t)| r == rel && leads(t) == *target) {
            unlink(&to.join(rel)).map_err(|e| failed(rel, &e))?;
        }
    }
    for rel in here.dirs.iter().rev().filter(|rel| !dirs.contains(rel.as_path())) {
        fs::remove_dir(to.join(rel)).map_err(|e| failed(rel, &e))?;
    }
    for rel in &there.dirs {
        match fs::create_dir(to.join(rel)) {
            Err(e) if e.kind() != ErrorKind::AlreadyExists => return Err(failed(rel, &e)),
            _ => {}
        }
    }

    let have: HashMap<&Path, &Meta> = here.files.iter().map(|(rel, m)| (rel.as_path(), m)).collect();
    let (mut small, mut big) = (Vec::new(), Vec::new());
    for (rel, meta) in &there.files {
        let changed = last.is_some_and(|since| meta.modified >= since);
        if !changed && have.get(rel.as_path()).is_some_and(|there| meta.same(there)) {
            progress.file_done(meta.size, 0);
        } else if meta.size < BIG {
            small.push((rel, meta));
        } else {
            big.push((rel, meta));
        }
    }
    let one = |(rel, meta): &(&PathBuf, &Meta), buf: &mut Vec<u8>| {
        match copy(&from.join(rel), &to.join(rel), meta, last.is_some(), buf, progress) {
            Ok(()) => Ok(()),
            Err(Fault::Cancelled) => Err(Stop::Cancelled),
            // Gone or in use by now: the last time through has it.
            Err(Fault::Io(e)) if last.is_none() && (e.kind() == ErrorKind::NotFound || in_use(&e)) => Ok(()),
            Err(Fault::Io(e)) => Err(failed(rel, &e)),
        }
    };
    several(&small, AT_ONCE, &one)?;
    several(&big, 1, &one)?;
    for (rel, target) in &there.links {
        let at = to.join(rel);
        if fs::symlink_metadata(&at).is_err() {
            // (A Windows folder link needs the whole path.)
            let target = if cfg!(windows) { from.join(rel).with_file_name("").join(target) } else { target.clone() };
            link(&at, &leads(&target)).map_err(|e| failed(rel, &e))?;
        }
    }
    Ok(())
}

/// `work` on each of `items`, `at_once` at a time, up to the first that fails.
fn several<T: Sync>(
    items: &[T],
    at_once: usize,
    work: &(impl Fn(&T, &mut Vec<u8>) -> Result<(), Stop> + Sync),
) -> Result<(), Stop> {
    let next = AtomicUsize::new(0);
    let failed: Mutex<Option<Stop>> = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..at_once.min(items.len()) {
            s.spawn(|| {
                let mut buf = Vec::new();
                while let Some(item) = items.get(next.fetch_add(1, Relaxed)) {
                    if let Err(e) = work(item, &mut buf) {
                        // The others stop at their next file.
                        next.store(items.len(), Relaxed);
                        failed.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(e);
                        return;
                    }
                }
            });
        }
    });
    match failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

enum Fault {
    Cancelled,
    Io(io::Error),
}

impl From<io::Error> for Fault {
    fn from(e: io::Error) -> Fault {
        Fault::Io(e)
    }
}

/// Another program has the file open and doesn't share it.
fn in_use(e: &io::Error) -> bool {
    // ERROR_SHARING_VIOLATION and ERROR_LOCK_VIOLATION.
    cfg!(windows) && matches!(e.raw_os_error(), Some(32 | 33))
}

/// Copy one file. It gets the original's time last, so one that was cut short
/// never passes for the whole of it.
fn copy(from: &Path, to: &Path, was: &Meta, whole: bool, buf: &mut Vec<u8>, progress: &Progress) -> Result<(), Fault> {
    let mut src = File::open(from)?;
    // (One in the way can be read-only, or a link.)
    if fs::symlink_metadata(to).is_ok() {
        delete(to)?;
    }
    let mut dst = File::create(to)?;
    buf.resize(if was.size < BIG { 256 * 1024 } else { 4 * 1024 * 1024 }, 0);
    let mut done = 0;
    loop {
        if progress.stopped() {
            return Err(Fault::Cancelled);
        }
        let n = match src.read(buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        };
        dst.write_all(&buf[..n])?;
        done += n as u64;
        progress.bytes.fetch_add(n as u64, Relaxed);
        progress.copied.fetch_add(n as u64, Relaxed);
    }
    if whole && done != was.size {
        return Err(io::Error::other("it changed while it was copied").into());
    }
    #[cfg(unix)]
    dst.set_permissions(src.metadata()?.permissions())?;
    dst.set_times(FileTimes::new().set_modified(was.modified))?;
    // (After the last time through, the old ones go.)
    if done >= SURE || whole {
        dst.sync_all()?;
    }
    progress.file_done(was.size, done);
    Ok(())
}

/// Delete a file, a read-only one too (Git's are).
fn delete(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() == ErrorKind::PermissionDenied => {
            let mut rights = fs::symlink_metadata(path)?.permissions();
            // (Only Windows minds: elsewhere it's the folder's rights.)
            #[allow(clippy::permissions_set_readonly_false)]
            rights.set_readonly(false);
            fs::set_permissions(path, rights)?;
            fs::remove_file(path)
        }
        done => done,
    }
}

/// Delete a folder and all in it. Links in it go, not what they lead to.
pub fn remove(root: &Path, progress: &Progress) -> Result<(), String> {
    if is_link(root) {
        return Err(format!("{} is a link", root.display()));
    }
    let found = match list(root, progress) {
        Ok(found) => found,
        Err(_) if !root.exists() => return Ok(()),
        Err(Stop::Failed(e)) => return Err(e),
        Err(Stop::Cancelled) => return Err("Stopped".into()),
    };
    progress.start(&found.files);
    let mut left = None;
    let failed = Mutex::new(&mut left);
    let _ = several(&found.files, AT_ONCE, &|(rel, meta): &(PathBuf, Meta), _: &mut Vec<u8>| {
        if let Err(e) = delete(&root.join(rel))
            && e.kind() != ErrorKind::NotFound
        {
            // The rest can still go.
            **failed.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!("Couldn't delete {}: {e}", rel.display()));
        }
        progress.file_done(meta.size, 0);
        Ok(())
    });
    match (left, fs::remove_dir_all(root)) {
        (_, Ok(())) => Ok(()),
        (_, Err(e)) if e.kind() == ErrorKind::NotFound => Ok(()),
        (Some(why), _) => Err(why),
        (None, Err(e)) => Err(format!("Couldn't delete {}: {e}", root.display())),
    }
}

/// `path` itself is a link.
pub fn is_link(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink())
}

/// Take a link away, and only a link.
pub fn unlink(path: &Path) -> io::Result<()> {
    if !is_link(path) {
        return Err(io::Error::other(format!("{} isn't a link", path.display())));
    }
    // Windows deletes a link to a folder as a folder.
    if cfg!(windows) && fs::remove_dir(path).is_ok() { Ok(()) } else { fs::remove_file(path) }
}

/// Make `at` lead to the folder `to`.
#[cfg(unix)]
pub fn link(at: &Path, to: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(to, at)
}

/// Make `at` lead to the folder `to`: a junction, which unlike a symbolic link
/// anyone may make. It works for every drive in or on this PC.
#[cfg(windows)]
pub fn link(at: &Path, to: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt as _;
    use std::os::windows::fs::OpenOptionsExt as _;
    use std::os::windows::io::AsRawHandle as _;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn DeviceIoControl(
            file: *mut std::ffi::c_void,
            code: u32,
            give: *const u8,
            give_len: u32,
            get: *mut u8,
            get_len: u32,
            got: *mut u32,
            overlapped: *mut std::ffi::c_void,
        ) -> i32;
    }
    const FSCTL_SET_REPARSE_POINT: u32 = 0x0009_00A4;
    const MOUNT_POINT: u32 = 0xA000_0003;
    const BACKUP_SEMANTICS: u32 = 0x0200_0000; // Opens a folder.
    const OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    // The path twice, as the system uses it and as it's shown, each ended by a 0.
    let shown: Vec<u16> = to.as_os_str().encode_wide().collect();
    let used: Vec<u16> = r"\??\".encode_utf16().chain(shown.iter().copied()).collect();
    let bytes = |s: &[u16]| (s.len() * 2) as u16;
    let paths: Vec<u8> = used.iter().chain(&[0]).chain(&shown).chain(&[0]).flat_map(|c| c.to_le_bytes()).collect();
    if paths.len() + 8 > 16 * 1024 - 8 {
        return Err(io::Error::other("the path is too long"));
    }
    let mut data = MOUNT_POINT.to_le_bytes().to_vec();
    for part in [paths.len() as u16 + 8, 0, 0, bytes(&used), bytes(&used) + 2, bytes(&shown)] {
        data.extend(part.to_le_bytes());
    }
    data.extend(paths);

    fs::create_dir(at)?;
    let made = fs::OpenOptions::new()
        .write(true)
        .custom_flags(BACKUP_SEMANTICS | OPEN_REPARSE_POINT)
        .open(at)
        .and_then(|folder| {
            let mut got = 0;
            // SAFETY: the handle is open for as long as `folder` is, `data` is
            // read up to its length, and nothing is written back but `got`.
            let ok = unsafe {
                DeviceIoControl(
                    folder.as_raw_handle(),
                    FSCTL_SET_REPARSE_POINT,
                    data.as_ptr(),
                    data.len() as u32,
                    std::ptr::null_mut(),
                    0,
                    &mut got,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
        });
    if made.is_err() {
        let _ = fs::remove_dir(at);
    }
    made
}

#[cfg(test)]
thread_local! {
    /// Tests have one drive: this has any folder pass for being on another.
    pub static OTHER_DRIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the folder `dir` can be written to, and is on the same drive as the
/// folder `from`: moving there is then just a new name.
pub fn same_drive(from: &Path, dir: &Path) -> io::Result<bool> {
    #[cfg(test)]
    if OTHER_DRIVE.get() {
        return Ok(false);
    }
    let name = format!(".clarity-tagflow-{}", std::process::id());
    let (here, there) = (dir.join(&name), from.join(&name));
    fs::write(&here, b"")?;
    let same = fs::rename(&here, &there).is_ok();
    let _ = fs::remove_file(if same { there } else { here });
    Ok(same)
}

/// `path` is on another computer.
#[cfg(windows)]
pub fn on_network(path: &Path) -> bool {
    use std::os::windows::ffi::OsStrExt as _;
    use std::path::{Component, Prefix};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDriveTypeW(root: *const u16) -> u32;
    }
    const REMOTE: u32 = 4;
    let Some(Component::Prefix(prefix)) = path.components().next() else { return false };
    match prefix.kind() {
        Prefix::Disk(_) | Prefix::VerbatimDisk(_) => {
            let root: Vec<u16> = prefix.as_os_str().encode_wide().chain([b'\\' as u16, 0]).collect();
            // SAFETY: `root` ends with a 0 and outlives the call.
            unsafe { GetDriveTypeW(root.as_ptr()) == REMOTE }
        }
        Prefix::UNC(..) | Prefix::VerbatimUNC(..) => true,
        _ => false,
    }
}

#[cfg(not(windows))]
pub fn on_network(_: &Path) -> bool {
    false
}
