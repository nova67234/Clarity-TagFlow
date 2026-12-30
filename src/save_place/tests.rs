use std::collections::BTreeMap;
use std::sync::atomic::AtomicUsize;

use super::files::{OTHER_DRIVE, is_link, link, remove, sync, unlink};
use super::view::{Now, Offer, Page, Shown};
use super::window::{Click, Step, Window};
use super::*;

/// A folder of the test's own in the temporary files, with a made-up profile in
/// it and files in that. Gone when the test is over.
struct Pc {
    root: PathBuf,
    home: PathBuf,
}

impl Pc {
    /// `other_drive`: moving away from it takes a copy.
    fn new(other_drive: bool) -> Pc {
        static N: AtomicUsize = AtomicUsize::new(0);
        OTHER_DRIVE.set(other_drive);
        let name = format!("clarity_save_place_{}_{}", std::process::id(), N.fetch_add(1, Relaxed));
        let root = std::env::temp_dir().join(name);
        let home = root.join("Roaming").join(FOLDER);
        let pc = Pc { root, home };
        for (file, text) in [
            ("data/app.ron", "settings"),
            ("tools/ai_chat.json", "chats"),
            ("tools/comfyui/venv/pyvenv.cfg", "home = somewhere"),
            ("tools/comfyui/outputs/ネコ 🐈.png", "a cat"),
            ("tools/comfyui/.git/objects/ab/cdef", "read only"),
            ("tools/empty.txt", ""),
        ] {
            pc.write(file, text);
        }
        // Over the size that's copied on its own.
        fs::write(pc.home.join("tools/model.gguf"), vec![7u8; 9 * 1024 * 1024]).unwrap();
        fs::create_dir_all(pc.home.join("tools/an empty folder")).unwrap();
        let git = pc.home.join("tools/comfyui/.git/objects/ab/cdef");
        let mut rights = fs::metadata(&git).unwrap().permissions();
        rights.set_readonly(true);
        fs::set_permissions(git, rights).unwrap();
        // A link to a folder of someone else's, which has to outlive all this.
        fs::create_dir_all(pc.root.join("others")).unwrap();
        fs::write(pc.root.join("others/keep.txt"), "not ours").unwrap();
        link(&pc.home.join("tools/linked"), &pc.root.join("others")).unwrap();
        pc
    }

    fn write(&self, file: &str, text: &str) {
        let path = self.home.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn drive(&self, name: &str) -> PathBuf {
        let dir = self.root.join(name);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn plan(&self, to: PathBuf) -> Plan {
        let plan = Plan::new(place(&self.home), to);
        plan.save(&self.home).unwrap();
        plan
    }

    /// A whole move to `to`.
    fn move_to(&self, to: &Path) {
        make_copy(&self.home, self.plan(to.to_path_buf()), &Progress::default()).unwrap();
        let mut plan = Plan::read(&self.home).unwrap();
        assert_eq!(plan.stage, Stage::Ready);
        switch(&self.home, &mut plan, &Progress::default()).unwrap();
    }

    /// The files in `dir` with what's in them, and its folders.
    fn all(dir: &Path) -> BTreeMap<String, Vec<u8>> {
        let mut all = BTreeMap::new();
        let mut dirs = vec![dir.to_path_buf()];
        while let Some(d) = dirs.pop() {
            for entry in fs::read_dir(&d).unwrap().flatten() {
                let path = entry.path();
                let name = path.strip_prefix(dir).unwrap().to_string_lossy().replace('\\', "/");
                if path.is_dir() {
                    all.insert(name + "/", Vec::new());
                    dirs.push(path);
                } else {
                    all.insert(name, fs::read(&path).unwrap());
                }
            }
        }
        all
    }

    /// The files are all in `to`, the app finds them where it always did, and
    /// nothing else is left of the move.
    fn assert_moved(&self, to: &Path, files: &BTreeMap<String, Vec<u8>>) {
        assert_eq!(place(&self.home), to);
        assert!(!is_link(to));
        assert_eq!(&Pc::all(&self.home), files);
        assert_eq!(fs::read_to_string(self.root.join("others/keep.txt")).unwrap(), "not ours");
        let profile: Vec<_> =
            fs::read_dir(self.home.parent().unwrap()).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(profile, [FOLDER], "nothing left beside it");
        assert!(first(&self.home, false).is_none(), "the app can start");
    }
}

impl Drop for Pc {
    fn drop(&mut self) {
        OTHER_DRIVE.set(false);
        remove(&self.root, &Progress::default()).unwrap();
    }
}

#[test]
fn all_of_it_moves_to_another_drive_and_the_old_paths_still_work() {
    let pc = Pc::new(true);
    let to = pc.drive("D").join(FOLDER);
    let progress = Progress::default();
    make_copy(&pc.home, pc.plan(to.clone()), &progress).unwrap();
    assert_eq!(progress.part(), 1.0);
    assert_eq!(Pc::all(&to), Pc::all(&pc.home));
    assert_eq!(place(&pc.home), pc.home, "until the restart it's used where it was");

    // The app goes on being used until then.
    pc.write("tools/ai_chat.json", "chatS"); // (As long as before.)
    pc.write("tools/comfyui/outputs/new/dog.png", "a dog");
    fs::remove_file(pc.home.join("tools/comfyui/outputs/ネコ 🐈.png")).unwrap();
    fs::remove_dir(pc.home.join("tools/an empty folder")).unwrap();
    pc.write("tools/an empty folder", "a file by that name");
    let files = Pc::all(&pc.home);

    let mut plan = Plan::read(&pc.home).unwrap();
    assert!(matches!(first(&pc.home, false), Some(First::Switch(_))));
    assert!(first(&pc.home, true).is_none(), "it can wait");
    switch(&pc.home, &mut plan, &Progress::default()).unwrap();
    pc.assert_moved(&to, &files);
    // Written the way the app does, it's on the new drive.
    pc.write("tools/later.txt", "new");
    assert_eq!(fs::read_to_string(to.join("tools/later.txt")).unwrap(), "new");
}

#[test]
fn on_the_same_drive_it_only_gets_a_new_name() {
    let pc = Pc::new(false);
    let (to, files) = (pc.drive("D").join(FOLDER), Pc::all(&pc.home));
    make_copy(&pc.home, pc.plan(to.clone()), &Progress::default()).unwrap();
    assert!(!to.exists(), "nothing's copied");
    let mut plan = Plan::read(&pc.home).unwrap();
    switch(&pc.home, &mut plan, &Progress::default()).unwrap();
    pc.assert_moved(&to, &files);
}

#[test]
fn it_moves_on_and_back_again() {
    for other_drive in [true, false] {
        let pc = Pc::new(other_drive);
        let files = Pc::all(&pc.home);
        let (d, e) = (pc.drive("D").join(FOLDER), pc.drive("E").join(FOLDER));
        pc.move_to(&d);
        pc.move_to(&e);
        pc.assert_moved(&e, &files);
        assert!(!d.exists());
        pc.move_to(&pc.home);
        pc.assert_moved(&pc.home, &files);
        assert!(!is_link(&pc.home) && !e.exists());
    }
}

/// The switch fails: the files are where they were, and the next try works.
#[test]
fn a_switch_that_fails_leaves_everything_as_it_was() {
    let pc = Pc::new(true);
    let (d, e) = (pc.drive("D").join(FOLDER), pc.drive("E").join(FOLDER));
    let files = Pc::all(&pc.home);
    // From the profile, then from another drive.
    for to in [&d, &e] {
        let from = place(&pc.home);
        make_copy(&pc.home, pc.plan(to.clone()), &Progress::default()).unwrap();
        let mut plan = Plan::read(&pc.home).unwrap();
        let as_it_was = |pc: &Pc| {
            assert_eq!(place(&pc.home), from);
            assert_eq!(Pc::all(&pc.home), files);
            assert_eq!(Plan::read(&pc.home).unwrap().stage, Stage::Ready);
        };

        // A program has a file open. (Elsewhere than on Windows that's no
        // hindrance.)
        #[cfg(windows)]
        {
            let open = fs::File::open(from.join("tools/model.gguf")).unwrap();
            let why = switch(&pc.home, &mut plan, &Progress::default()).unwrap_err();
            assert!(why.contains("still using your files"), "{why}");
            as_it_was(&pc);
            drop(open);
        }

        // It's stopped in the copying.
        let stopped = Progress::default();
        stopped.stop();
        assert!(switch(&pc.home, &mut plan, &stopped).is_err());
        as_it_was(&pc);

        // The drive's gone.
        let (drive, unplugged) = (to.parent().unwrap(), pc.root.join("unplugged"));
        fs::rename(drive, &unplugged).unwrap();
        let why = switch(&pc.home, &mut plan, &Progress::default()).unwrap_err();
        assert!(why.contains("plugged in"), "{why}");
        as_it_was(&pc);
        fs::rename(&unplugged, drive).unwrap();

        // The copy was deleted by hand: it's made again.
        remove(to, &Progress::default()).unwrap();
        switch(&pc.home, &mut plan, &Progress::default()).unwrap();
        pc.assert_moved(to, &files);
    }
}

/// The PC goes off in the middle of the switch, at any point of it.
#[test]
fn a_switch_cut_short_is_finished_the_next_time() {
    for (other_drive, back) in [(true, false), (false, false), (true, true), (false, true)] {
        for point in 0..5 {
            let pc = Pc::new(other_drive);
            let files = Pc::all(&pc.home);
            let mut to = pc.drive("D").join(FOLDER);
            if back {
                pc.move_to(&to);
                to = pc.home.clone();
            }
            make_copy(&pc.home, pc.plan(to.clone()), &Progress::default()).unwrap();
            let mut plan = Plan::read(&pc.home).unwrap();
            let copy = plan.copy(&pc.home);
            // What the switch does, up to that point.
            set_out(&pc.home, &mut plan, &copy).unwrap();
            assert_eq!(plan.aside == copy, !other_drive);
            if point >= 1 {
                fs::rename(&plan.from, &plan.aside).unwrap();
            }
            if point >= 2 && back {
                unlink(&pc.home).unwrap();
            }
            if point >= 3 {
                if back { fs::rename(&copy, &pc.home).unwrap() } else { link(&pc.home, &to).unwrap() }
            }
            if point >= 4 {
                plan.stage = Stage::Cleaning;
                plan.save(&pc.home).unwrap();
            } else {
                assert!(matches!(first(&pc.home, true), Some(First::Switch(_))), "that can't wait");
            }

            let mut plan = Plan::read(&pc.home).unwrap();
            switch(&pc.home, &mut plan, &Progress::default()).unwrap();
            println!("other drive {other_drive}, back {back}, point {point}");
            pc.assert_moved(&to, &files);
        }
    }
}

/// In the middle of a switch an app that knows nothing of it was started, found
/// no files and began anew: those mustn't take the place of the user's.
#[test]
fn a_fresh_start_in_between_never_replaces_the_files() {
    for (other_drive, back) in [(true, false), (false, false), (true, true), (false, true)] {
        // The next try fails at first, or works right away.
        for fails in [true, false] {
            let pc = Pc::new(other_drive);
            let (d, files) = (pc.drive("D").join(FOLDER), Pc::all(&pc.home));
            let mut to = d;
            if back {
                pc.move_to(&to);
                to = pc.home.clone();
            }
            make_copy(&pc.home, pc.plan(to.clone()), &Progress::default()).unwrap();
            let mut plan = Plan::read(&pc.home).unwrap();
            let copy = plan.copy(&pc.home);
            set_out(&pc.home, &mut plan, &copy).unwrap();
            fs::rename(&plan.from, &plan.aside).unwrap();
            if back {
                unlink(&pc.home).unwrap();
            }
            pc.write("data/app.ron", "fresh");

            if fails {
                // The new drive's gone for now.
                let (near, away) = (copy.parent().unwrap(), pc.root.join("away"));
                let whole = plan.aside == copy;
                if !back && !whole {
                    fs::rename(near, &away).unwrap();
                    assert!(switch(&pc.home, &mut plan, &Progress::default()).is_err());
                    fs::rename(&away, near).unwrap();
                } else {
                    put_back(&pc.home, &mut plan).unwrap();
                }
                assert_eq!(place(&pc.home), plan.from);
                assert_eq!(Pc::all(&pc.home), files);
            }
            switch(&pc.home, &mut plan, &Progress::default()).unwrap();
            println!("other drive {other_drive}, back {back}, fails {fails}");
            assert_eq!(place(&pc.home), to);
            assert_eq!(Pc::all(&pc.home), files);
            let kept: Vec<_> = fs::read_dir(pc.home.parent().unwrap())
                .unwrap()
                .flatten()
                .filter(|e| e.file_name() != FOLDER)
                .map(|e| fs::read_to_string(e.path().join("data/app.ron")).unwrap())
                .collect();
            assert_eq!(kept, ["fresh"], "that's kept too, and nothing else is left");
        }
    }
}

#[test]
fn a_folder_of_the_users_by_the_old_names_is_left_alone() {
    let pc = Pc::new(true);
    let (to, files) = (pc.drive("D").join(FOLDER), Pc::all(&pc.home));
    make_copy(&pc.home, pc.plan(to.clone()), &Progress::default()).unwrap();
    let theirs = beside(&pc.home, ".old");
    fs::create_dir(&theirs).unwrap();
    fs::write(theirs.join("mine.txt"), "mine").unwrap();
    let mut plan = Plan::read(&pc.home).unwrap();
    switch(&pc.home, &mut plan, &Progress::default()).unwrap();
    assert_eq!(Pc::all(&to), files);
    assert_eq!(fs::read_to_string(theirs.join("mine.txt")).unwrap(), "mine");
}

/// The user put something in the folder to move to before the restart.
#[test]
fn files_of_the_users_in_the_new_place_are_left_alone() {
    let pc = Pc::new(false);
    let (to, files) = (pc.drive("D").join(FOLDER), Pc::all(&pc.home));
    make_copy(&pc.home, pc.plan(to.clone()), &Progress::default()).unwrap();
    fs::create_dir(&to).unwrap();
    fs::write(to.join("mine.txt"), "mine").unwrap();
    let mut plan = Plan::read(&pc.home).unwrap();
    let why = switch(&pc.home, &mut plan, &Progress::default()).unwrap_err();
    assert!(why.contains("has files in it by now"), "{why}");
    assert_eq!((place(&pc.home), Pc::all(&pc.home)), (pc.home.clone(), files));
    undo(&pc.home);
    assert_eq!(fs::read_to_string(to.join("mine.txt")).unwrap(), "mine");
}

/// Moving on from one drive to another, and the first is unplugged by the
/// restart: the copy on the second may lack what's new, so it isn't taken.
#[test]
fn the_old_drive_has_to_be_there_too() {
    let pc = Pc::new(true);
    let (d, e) = (pc.drive("D"), pc.drive("E").join(FOLDER));
    pc.move_to(&d.join(FOLDER));
    make_copy(&pc.home, pc.plan(e.clone()), &Progress::default()).unwrap();
    pc.write("tools/new.txt", "new");
    let (files, away) = (Pc::all(&pc.home), pc.root.join("away"));
    fs::rename(&d, &away).unwrap();
    let mut plan = Plan::read(&pc.home).unwrap();
    let why = switch(&pc.home, &mut plan, &Progress::default()).unwrap_err();
    assert!(why.contains("plugged in"), "{why}");
    fs::rename(&away, &d).unwrap();
    assert_eq!((place(&pc.home), Pc::all(&pc.home)), (d.join(FOLDER), files.clone()));
    switch(&pc.home, &mut plan, &Progress::default()).unwrap();
    pc.assert_moved(&e, &files);
}

/// The app can be open twice, or be started again while a switch is made.
#[test]
fn only_one_program_at_a_time_moves() {
    let pc = Pc::new(true);
    pc.plan(pc.drive("D").join(FOLDER));
    let mine = turn(&pc.home);
    assert!(mine.is_some());
    assert!(turn(&pc.home).is_none(), "another has it");
    drop(mine);
    let next = turn(&pc.home);
    assert!(next.is_some());
    Plan::done(&pc.home);
    drop(next);
    assert_eq!(fs::read_dir(pc.home.parent().unwrap()).unwrap().count(), 1, "no trace of it is left");
}

#[test]
fn a_copy_that_was_stopped_carries_on_or_goes() {
    let pc = Pc::new(true);
    let (to, files) = (pc.drive("D").join(FOLDER), Pc::all(&pc.home));
    let plan = pc.plan(to.clone());
    // Half there: one whole, one cut short.
    fs::create_dir_all(to.join("tools")).unwrap();
    fs::write(to.join("tools/model.gguf"), vec![7u8; 4 * 1024 * 1024]).unwrap();
    sync(&pc.home.join("data"), &to.join("data"), None, &Progress::default()).unwrap();
    assert!(first(&pc.home, false).is_none(), "the app can start, and goes on with it");

    let progress = Progress::default();
    make_copy(&pc.home, plan.clone(), &progress).unwrap();
    assert_eq!(Pc::all(&to), files);
    // (What the link leads to isn't copied either.)
    let all: usize = files.values().map(Vec::len).sum::<usize>() - "not ours".len();
    assert_eq!(progress.copied.load(Relaxed) as usize, all - "settings".len(), "what was there isn't copied again");

    undo(&pc.home);
    assert!(!to.exists() && Plan::read(&pc.home).is_none());
    assert_eq!(Pc::all(&pc.home), files);
    assert_eq!(fs::read_to_string(pc.root.join("others/keep.txt")).unwrap(), "not ours");
}

/// On USB sticks a file's time is a rounded one.
#[test]
fn a_rounded_time_is_still_the_same_file() {
    let pc = Pc::new(true);
    let to = pc.drive("D").join(FOLDER);
    sync(&pc.home, &to, None, &Progress::default()).unwrap();
    let at = |secs: f64| SystemTime::UNIX_EPOCH + Duration::from_secs_f64(secs);
    let copied = |mine: f64, theirs: f64| {
        for (dir, time) in [(&pc.home, mine), (&to, theirs)] {
            let file = fs::OpenOptions::new().write(true).open(dir.join("tools/ai_chat.json")).unwrap();
            file.set_modified(at(time)).unwrap();
        }
        let progress = Progress::default();
        sync(&pc.home, &to, None, &progress).unwrap();
        progress.copied.load(Relaxed) > 0
    };
    assert!(!copied(1_700_000_001.234_567, 1_700_000_002.0));
    assert!(!copied(1_700_000_001.234_567, 1_700_000_001.23));
    assert!(copied(1_700_000_001.234_567, 1_700_000_001.345_678));
    assert!(copied(1_700_000_001.234_567, 1_700_000_004.0));
}

#[test]
fn where_the_files_can_go() {
    let pc = Pc::new(false);
    let (d, home) = (pc.drive("D"), &pc.home);
    let to = |picked: &Path| check(home, picked, 1000, 1000);
    assert_eq!(to(&d), Ok(d.join(FOLDER)), "in a folder of their own");
    // One by that name does as it is while it's empty.
    let own = pc.drive("E").join(FOLDER);
    fs::create_dir(&own).unwrap();
    assert_eq!(to(&own), Ok(own.clone()));
    assert_eq!(to(own.parent().unwrap()), Ok(own.clone()));
    fs::write(own.join("a.txt"), "theirs").unwrap();
    assert!(to(own.parent().unwrap()).unwrap_err().contains("with files in it"));

    for there in [home.as_path(), home.parent().unwrap()] {
        assert!(to(there).unwrap_err().contains("already there"));
    }
    assert!(to(&home.join("tools")).unwrap_err().contains("inside the folder"));
    #[cfg(windows)]
    assert!(to(Path::new(r"\\server\share")).unwrap_err().contains("network"));
    assert!(to(&pc.root.join("no such folder")).unwrap_err().contains("Can't save there"));
    OTHER_DRIVE.set(true);
    let why = check(home, &d, u64::MAX / 2, 1000).unwrap_err();
    assert!(why.starts_with("Not enough room there"), "{why}");

    // Moved, the way back is open and the link is known for what it is.
    pc.move_to(&d.join(FOLDER));
    assert_eq!(to(home.parent().unwrap()), Ok(home.clone()));
    assert_eq!(to(home), Ok(home.clone()));
    assert!(to(&d).unwrap_err().contains("already there"));
    assert!(to(&home.join("tools")).unwrap_err().contains("inside the folder"));
    assert!(to(&d.join(FOLDER).join("tools")).unwrap_err().contains("inside the folder"));
    let left: Vec<_> = fs::read_dir(&d).unwrap().flatten().map(|e| e.file_name()).collect();
    assert_eq!(left, [FOLDER], "trying it leaves nothing behind");
}

/// The drive isn't plugged in: the app doesn't begin anew by itself.
#[test]
fn a_missing_drive_is_asked_for() {
    let pc = Pc::new(true);
    let (d, files) = (pc.drive("D"), Pc::all(&pc.home));
    pc.move_to(&d.join(FOLDER));
    let e = pc.root.join("E");
    fs::rename(&d, &e).unwrap(); // Its letter changed.

    let ctx = egui::Context::default();
    let missing = first(&pc.home, true).unwrap();
    assert!(matches!(&missing, First::Missing(place) if *place == d.join(FOLDER)));
    let mut window = Window::new(pc.home.clone(), missing, &ctx);
    window.act(Click::Retry, &ctx);
    assert!(matches!(window.step, Step::Missing(..)), "still not there");
    window.found(pc.root.join("others"));
    assert!(matches!(&window.step, Step::Missing(_, Some(why)) if why.contains("aren't in that folder")));
    window.found(e.clone());
    assert!(matches!(window.step, Step::Open(&[])));
    pc.assert_moved(&e.join(FOLDER), &files);

    fs::rename(&e, &d).unwrap();
    let mut window = Window::new(pc.home.clone(), first(&pc.home, false).unwrap(), &ctx);
    window.act(Click::Fresh, &ctx);
    assert!(matches!(window.step, Step::Open(&[])));
    assert!(!pc.home.exists() && first(&pc.home, false).is_none());
    assert_eq!(Pc::all(&d.join(FOLDER)), files, "what's there is left alone");
}

#[test]
fn the_window_makes_the_switch_and_says_what_went_wrong() {
    let pc = Pc::new(false);
    let (to, files) = (pc.drive("D").join(FOLDER), Pc::all(&pc.home));
    make_copy(&pc.home, pc.plan(to.clone()), &Progress::default()).unwrap();
    let ctx = egui::Context::default();
    let wait = |window: &mut Window| {
        let since = Instant::now();
        while matches!(window.step, Step::Switching { .. }) {
            assert!(since.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(5));
            window.tick();
        }
    };
    let drive = pc.root.join("D");
    fs::remove_dir(&drive).unwrap();
    let mut window = Window::new(pc.home.clone(), first(&pc.home, false).unwrap(), &ctx);
    wait(&mut window);
    assert!(matches!(&window.step, Step::Failed(why) if why.contains("plugged in")));
    fs::create_dir(&drive).unwrap();
    window.act(Click::Retry, &ctx);
    wait(&mut window);
    assert!(matches!(window.step, Step::Open(&[])));
    pc.assert_moved(&to, &files);
}

/// The section on the page: each thing it can say, with its buttons.
#[test]
fn the_page_offers_a_move_and_follows_it() {
    use crate::slider::rig::Rig;
    let shown = |now: Now| Shown {
        place: PathBuf::from(r"C:\Users\me\Clarity TagFlow"),
        size: Some(286 * 1024 * 1024 * 1024),
        moved: false,
        now,
    };
    let to = PathBuf::from(r"D:\Clarity TagFlow");
    let mut rig = Rig::new((Page::default(), true), |ui, (page, on)| super::view::show(ui, page, *on));
    crate::install_fallback_fonts(&rig.ctx);
    rig.screen = egui::vec2(700.0, 400.0);
    let mut look = |now: Now| {
        rig.state.0.pretend = Some(shown(now));
        rig.idle();
        let words = [
            "Change…", "Move back", "Move", "Cancel", "Try again", "Restart", "OK", "Moving", "Done", "42%",
            "Moving your files", "Ready to switch", "The move stopped", "Can't move there", "Checking that folder…",
            "Move everything to D:\\Clarity TagFlow?",
        ];
        words.into_iter().filter(|w| !rig.texts(w).is_empty()).collect::<Vec<_>>()
    };
    assert_eq!(look(Now::Nothing), ["Change…"]);
    assert_eq!(look(Now::Checking), ["Change…", "Checking that folder…"]);
    let offer = Offer { to: to.clone(), copy: Some(5), free: Some(6) };
    assert_eq!(look(Now::Offered(offer)), ["Change…", "Move", "Cancel", "Move everything to D:\\Clarity TagFlow?"]);
    assert_eq!(look(Now::Refused("Full.".into())), ["Change…", "OK", "Can't move there"]);
    let moving = Now::Moving { to: to.clone(), percent: 42, bytes: 1, all: 2, left: None };
    assert_eq!(look(moving), ["Cancel", "Moving", "42%", "Moving your files"]);
    assert_eq!(look(Now::Ready(to)), ["Cancel", "Restart", "Done", "Ready to switch"]);
    assert_eq!(look(Now::Failed("Full.".into())), ["Cancel", "Try again", "The move stopped"]);
}
