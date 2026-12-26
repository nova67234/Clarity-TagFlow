//! A real training run on this PC's graphics card: the check that the trainer
//! works end to end, which nothing else here can make (every other test runs
//! a stand-in for the trainer).
//!
//! ```text
//! CLARITY_TRAIN_DATASET=<a folder of images> cargo test real_run -- --ignored --nocapture
//! ```
//!
//! (`CLARITY_TRAIN_RES`, 512 to 1280, sets the size it trains and previews
//! at: 768 unless given, 512 for a quicker pass.)
//!
//! It trains a small Krea 2 LoRA the way the AI Training tab does — the
//! trainer must be set up there first — in two runs:
//!
//! 1. a fresh run of 100 steps with previews, stopped just after its step-50
//!    checkpoint: staging, both caches, the Step 0 previews, training,
//!    a checkpoint, its previews, and Stop;
//! 2. that run continued from its checkpoint to step 100: the steps, previews
//!    and checkpoints counted on from 50, the finished LoRA, and its copy in
//!    ComfyUI's LoRAs folder.
//!
//! Both stay in the tab's list of runs, and the LoRA (`zz_trainer_check`) in
//! Text to Image's — delete them there afterwards. With previews drawn on the
//! RAW model it takes about forty minutes on a 16 GB card at 768.

use super::*;

/// What was checked, and how it came out: every check is made, so one that
/// fails early doesn't hide the rest.
#[derive(Default)]
struct Checks {
    lines: Vec<(bool, String)>,
}

impl Checks {
    fn check(&mut self, ok: bool, what: impl Into<String>) {
        let what = what.into();
        println!("[check] {} {what}", if ok { "ok  " } else { "FAIL" });
        self.lines.push((ok, what));
    }
}

/// What a run reported while it ran.
#[derive(Default)]
struct Seen {
    stages: Vec<String>,
    progress: Vec<(u32, u32, Option<f32>, Option<f32>)>,
    previews: Vec<(u32, PromptRole, PathBuf)>,
    checkpoints: Vec<(u32, PathBuf)>,
}

/// Run `cfg` as this PC's own run, printing what it reports; `stop_after`
/// presses Stop once that step has been reported.
fn run(source: &RunSource, cfg: &Krea2JobConfig, gpu: &LocalGpu, stop_after: Option<u32>) -> (Result<RunResult, String>, Seen) {
    let started = Instant::now();
    let cancel = Arc::new(AtomicBool::new(false));
    let stop = cancel.clone();
    let mut seen = Seen::default();
    let res = run_training(source, cfg, gpu, RunFor::ThisPc, &cancel, &mut |ev| {
        let at = started.elapsed().as_secs();
        let at = format!("{:02}:{:02}", at / 60, at % 60);
        match ev {
            EngineEvent::Stage(text) => {
                println!("[{at}] STAGE {text}");
                seen.stages.push(text);
            }
            EngineEvent::Log(line) => println!("[{at}] {line}"),
            EngineEvent::Progress { step, total_steps, loss, secs_per_step } => {
                println!("[{at}] STEP {step}/{total_steps} loss {loss:?} {secs_per_step:?} s/step");
                seen.progress.push((step, total_steps, loss, secs_per_step));
                if stop_after.is_some_and(|after| step >= after) && !stop.swap(true, Ordering::SeqCst) {
                    println!("[{at}] -- pressing Stop --");
                }
            }
            EngineEvent::Preview { step, role, path } => {
                println!("[{at}] PREVIEW step {step} {} {}", role.label(), path.display());
                seen.previews.push((step, role, path));
            }
            EngineEvent::Checkpoint { step, path } => {
                println!("[{at}] CHECKPOINT step {step} {}", path.display());
                seen.checkpoints.push((step, path));
            }
        }
    });
    println!("== run ended after {} s: {:?}", started.elapsed().as_secs(), res.as_ref().map(|r| (r.final_step, &r.final_lora)));
    (res, seen)
}

/// The times a step took, as the run reported them, are a step's: none of
/// them several times the usual one (the trainer's own figure counts the
/// previews in — 438 s for a 6.6 s step, the first time this ran).
fn steady_speed(seen: &Seen) -> (bool, String) {
    let mut speeds: Vec<f32> = seen.progress.iter().filter_map(|p| p.3).collect();
    speeds.sort_by(f32::total_cmp);
    let (Some(least), Some(most)) = (speeds.first().copied(), speeds.last().copied()) else {
        return (false, "no speed was reported".into());
    };
    let median = speeds[speeds.len() / 2];
    (most <= median * 2.0 && least > 0.0, format!("{least:.2} to {most:.2} s/step, mostly {median:.2}"))
}

/// The steps previews were drawn at, and how many at each.
fn preview_steps(seen: &Seen) -> Vec<(u32, usize)> {
    let mut steps: Vec<(u32, usize)> = Vec::new();
    for (step, _, _) in &seen.previews {
        match steps.iter_mut().find(|(s, _)| s == step) {
            Some((_, n)) => *n += 1,
            None => steps.push((*step, 1)),
        }
    }
    steps.sort();
    steps
}

#[test]
#[ignore = "trains a real LoRA on this PC's graphics card (set CLARITY_TRAIN_DATASET)"]
fn real_run_stop_and_continue() {
    let folder = std::env::var("CLARITY_TRAIN_DATASET").expect("set CLARITY_TRAIN_DATASET to a folder of images");
    let dataset = DatasetSource::flat(Path::new(&folder));
    let install = inspect_install();
    assert!(install.ready(), "the trainer isn't set up: {:?}", install.missing_summary());
    let gpu = super::super::gpu::detect_local_gpu_fresh();
    println!("== graphics card: {} (free {:.1} GB)", gpu.label(), gpu.vram_free_gb);
    println!("== turbo previews: model {} · LoRA {}", install.turbo_dit.is_some(), install.turbo_lora.is_some());
    let mut checks = Checks::default();
    checks.check(gpu.can_train_krea2(), "the card is one Krea 2 trains on");

    let scan = dataset::scan_dataset(&dataset);
    println!("== dataset: {} usable images; notes {:?}; warning {:?}", scan.usable_count(), scan.notes(), scan.warning("tfcheck"));
    checks.check(scan.usable_count() > 0, "the folder has images to train on");

    let job = Krea2JobConfig {
        lora_name: "zz_trainer_check".into(),
        trigger_word: "tfcheck".into(),
        preset: TrainPreset::Style,
        steps: 100,
        learning_rate: TrainPreset::Style.default_lr(),
        rank: 16,
        alpha: 16,
        // (Smaller than the tab's 1024: the same path in half the time.)
        resolution: std::env::var("CLARITY_TRAIN_RES").ok().and_then(|res| res.parse().ok()).unwrap_or(768),
        preview_every: 50,
        checkpoint_every: 50,
        ..Default::default()
    }
    .sanitized();
    let loras = comfy_loras_dir();
    let installed = loras.join("zz_trainer_check.safetensors");
    assert!(!installed.exists(), "{} is already there: this check would overwrite it", installed.display());

    // --- 1: a fresh run, stopped after its first checkpoint. ---
    println!("\n===== run 1: 100 steps, stopped after step 52 =====");
    let source = RunSource { dataset: dataset.clone(), ..Default::default() };
    let (res, seen) = run(&source, &job, &gpu, Some(52));
    let first = match res {
        Ok(first) => first,
        Err(e) => panic!("run 1 failed: {e}"),
    };
    checks.check(first.final_step == 50, format!("a stopped run answers with its latest checkpoint's step (50): {}", first.final_step));
    let checkpoint = first.final_lora.clone().unwrap_or_default();
    checks.check(
        checkpoint.is_file() && checkpoint.file_name().is_some_and(|n| n.to_string_lossy().contains("step00000050")),
        format!("…and that checkpoint's file: {}", checkpoint.display()),
    );
    checks.check(lora_has_trainer_keys(&checkpoint), "the checkpoint is a LoRA in the trainer's format");
    checks.check(seen.checkpoints.iter().any(|(step, _)| *step == 50), format!("the step-50 checkpoint was reported: {:?}", seen.checkpoints));
    checks.check(preview_steps(&seen) == [(0, 3), (50, 3)], format!("three previews at step 0 and at step 50: {:?}", preview_steps(&seen)));
    checks.check(seen.previews.iter().all(|(_, _, path)| path.is_file()), "every preview reported is a file");
    let steps: Vec<u32> = seen.progress.iter().map(|p| p.0).collect();
    checks.check(
        steps.first().is_some_and(|s| *s <= 2) && steps.windows(2).all(|w| w[0] <= w[1]) && seen.progress.iter().all(|p| p.1 == 100),
        format!("progress counts up from the start, out of 100: {:?}…{:?}", steps.first(), steps.last()),
    );
    checks.check(seen.progress.iter().any(|p| p.2.is_some()), "the loss is read from the trainer's output");
    let (steady, speeds) = steady_speed(&seen);
    checks.check(steady, format!("a step's time leaves the previews out: {speeds}"));
    checks.check(!first.run_dir.join("dataset").exists() && !first.run_dir.join("cache").exists(), "the staged images and the caches are gone");
    let manifest = runs::RunManifest::load(&first.run_dir);
    checks.check(
        manifest.as_ref().is_some_and(|m| m.status == runs::RunStatus::Stopped && m.last_step >= 50 && m.dataset_folder == folder),
        format!("run.json says Stopped, where it got to, and the folder: {:?}", manifest.as_ref().map(|m| (m.status, m.last_step))),
    );
    checks.check(!runs::read_losses(&first.run_dir, 1000).is_empty(), "the loss curve is on disk for the tab");
    checks.check(first.installed_to_comfy.as_deref() == Some(installed.as_path()) && installed.is_file(), "the stopped run's LoRA is in ComfyUI's LoRAs folder");

    // --- 2: carried on from that checkpoint to the end. ---
    println!("\n===== run 2: continued from step 50 to step 100 =====");
    let next = job.continued(first.final_step).expect("50 steps are left");
    checks.check((next.steps, next.step_offset) == (50, 50), format!("the continued job: {} steps from {}", next.steps, next.step_offset));
    checks.check(next.learning_rate < job.learning_rate, format!("…at the schedule's learning rate by then: {:e}", next.learning_rate));
    let source = RunSource {
        dataset,
        init_weights: Some(checkpoint.clone()),
        continued_from: first.run_dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
    };
    let (res, seen) = run(&source, &next, &gpu, None);
    let second = match res {
        Ok(second) => second,
        Err(e) => {
            checks.check(false, format!("run 2 failed: {e}"));
            report(&checks);
            return;
        }
    };
    checks.check(second.final_step == 100, format!("the continued run ends at step 100: {}", second.final_step));
    let finished = second.output_dir.join("zz_trainer_check.safetensors");
    checks.check(second.final_lora.as_deref() == Some(finished.as_path()) && finished.is_file(), "its LoRA is the finished one");
    let steps: Vec<u32> = seen.progress.iter().map(|p| p.0).collect();
    checks.check(
        steps.first().is_some_and(|s| (50..=52).contains(s)) && steps.last() == Some(&100) && seen.progress.iter().all(|p| p.1 == 100),
        format!("progress counts on from 50 to 100, out of 100: {:?}…{:?}", steps.first(), steps.last()),
    );
    checks.check(
        preview_steps(&seen).iter().all(|(step, n)| *step == 100 && *n == 3) && !seen.previews.is_empty(),
        format!("no Step 0 previews again, three at step 100: {:?}", preview_steps(&seen)),
    );
    let (steady, speeds) = steady_speed(&seen);
    checks.check(steady, format!("a step's time leaves the previews out: {speeds}"));
    checks.check(
        seen.checkpoints.iter().map(|(step, path)| (*step, path.as_path())).collect::<Vec<_>>() == [(100, finished.as_path())],
        format!("the finished LoRA is the one file reported at step 100: {:?}", seen.checkpoints),
    );
    checks.check(
        !second.output_dir.join("zz_trainer_check-step00000050.safetensors").exists(),
        "the last step's checkpoint (the same weights again) isn't kept",
    );
    checks.check(first.run_dir.is_dir() && checkpoint.is_file(), "the run it continues is still there");
    let manifest = runs::RunManifest::load(&second.run_dir);
    checks.check(
        manifest.as_ref().is_some_and(|m| m.status == runs::RunStatus::Finished && m.last_step == 100 && m.continued_from == source.continued_from),
        format!("run.json says Finished at 100, and what it continues: {:?}", manifest.as_ref().map(|m| (m.status, m.last_step, &m.continued_from))),
    );
    checks.check(
        second.installed_to_comfy.as_deref() == Some(installed.as_path()) && installed.is_file() && !loras.join("zz_trainer_check_2.safetensors").exists(),
        format!("the finished LoRA replaced the stopped one in ComfyUI's LoRAs folder: {:?}", second.installed_to_comfy),
    );
    let header = read_safetensors_header(&installed);
    let meta = header.as_ref().and_then(|(header, _)| header.get("__metadata__")).and_then(|m| m.as_object()).cloned().unwrap_or_default();
    checks.check(
        meta.get("modelspec.trigger_phrase").and_then(|v| v.as_str()) == Some("tfcheck") && meta.get("clarity.preset").and_then(|v| v.as_str()) == Some("Style"),
        format!("the installed LoRA carries its trigger word and preset: {:?} / {:?}", meta.get("modelspec.trigger_phrase"), meta.get("clarity.preset")),
    );
    checks.check(
        std::fs::metadata(&installed).map(|m| m.len()).unwrap_or(0) >= std::fs::metadata(&finished).map(|m| m.len()).unwrap_or(u64::MAX),
        "…and all of the trainer's weights",
    );

    // What the tab's list of runs makes of the two.
    let listed = runs::list_runs();
    for (dir, status, last, total, checkpoints, previews) in [
        (&first.run_dir, runs::RunStatus::Stopped, 50, 100, 1, 6),
        (&second.run_dir, runs::RunStatus::Finished, 100, 100, 1, 3),
    ] {
        let info = listed.iter().find(|info| &info.dir == dir);
        checks.check(
            info.is_some_and(|i| i.status == status && !i.busy && i.last_step >= last && i.total_steps == total && i.checkpoints.len() == checkpoints && i.preview_count == previews),
            format!(
                "the list has {} as {status:?}: {:?}",
                dir.file_name().unwrap_or_default().to_string_lossy(),
                info.map(|i| (i.status, i.busy, i.last_step, i.total_steps, i.checkpoints.iter().map(|c| (c.step, c.is_final)).collect::<Vec<_>>(), i.preview_count))
            ),
        );
    }
    report(&checks);
}

/// Every check again, and a failure if any failed.
fn report(checks: &Checks) {
    println!("\n===== checks =====");
    for (ok, what) in &checks.lines {
        println!("{} {what}", if *ok { "ok  " } else { "FAIL" });
    }
    let failed = checks.lines.iter().filter(|(ok, _)| !ok).count();
    assert_eq!(failed, 0, "{failed} of {} checks failed", checks.lines.len());
}

/// More steps for a LoRA an earlier run finished, on this PC's card:
///
/// ```text
/// CLARITY_TRAIN_DATASET=<the images> CLARITY_TRAIN_FROM=<that run's folder> \
///   CLARITY_TRAIN_MORE=500 cargo test real_run_train_more -- --ignored --nocapture
/// ```
///
/// A new run that starts from that run's LoRA and counts on from its last
/// step, at the preset's learning rate again (the finished run's schedule
/// had brought its own down to nothing), with previews and a checkpoint
/// every 100 steps.
#[test]
#[ignore = "trains a real LoRA on this PC's graphics card (set CLARITY_TRAIN_DATASET and CLARITY_TRAIN_FROM)"]
fn real_run_train_more() {
    let folder = std::env::var("CLARITY_TRAIN_DATASET").expect("set CLARITY_TRAIN_DATASET to a folder of images");
    let from = PathBuf::from(std::env::var("CLARITY_TRAIN_FROM").expect("set CLARITY_TRAIN_FROM to the finished run's folder"));
    let more: u32 = std::env::var("CLARITY_TRAIN_MORE").ok().and_then(|n| n.parse().ok()).unwrap_or(500);
    let before = runs::RunManifest::load(&from).expect("that folder has no run.json");
    assert!(before.status == runs::RunStatus::Finished, "that run didn't finish: {:?}", before.status);
    let done = before.last_step;
    let name = before.job.lora_name.clone();
    let lora = from.join("output").join(format!("{name}.safetensors"));
    assert!(lora.is_file(), "{} isn't there", lora.display());
    let gpu = super::super::gpu::detect_local_gpu_fresh();
    println!("== graphics card: {} (free {:.1} GB)", gpu.label(), gpu.vram_free_gb);

    let job = Krea2JobConfig {
        steps: more,
        step_offset: done,
        learning_rate: before.job.preset.default_lr(),
        preview_every: 100,
        checkpoint_every: 100,
        // (The size it was trained at, unless another is asked for.)
        resolution: std::env::var("CLARITY_TRAIN_RES").ok().and_then(|res| res.parse().ok()).unwrap_or(before.job.resolution),
        ..before.job.clone()
    }
    .sanitized();
    let end = job.end_step();
    println!("\n===== {name}: {more} more steps, from {done} to {end} =====");
    let source = RunSource {
        dataset: DatasetSource::flat(Path::new(&folder)),
        init_weights: Some(lora),
        continued_from: from.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
    };
    let (res, seen) = run(&source, &job, &gpu, None);
    let run = match res {
        Ok(run) => run,
        Err(e) => panic!("the run failed: {e}"),
    };

    let mut checks = Checks::default();
    checks.check(run.final_step == end, format!("it ends at step {end}: {}", run.final_step));
    let steps: Vec<u32> = seen.progress.iter().map(|p| p.0).collect();
    checks.check(
        steps.first().is_some_and(|s| *s <= done + 2) && steps.last() == Some(&end) && steps.windows(2).all(|w| w[0] <= w[1]) && seen.progress.iter().all(|p| p.1 == end),
        format!("progress counts on from {done} to {end}: {:?}…{:?}", steps.first(), steps.last()),
    );
    let (steady, speeds) = steady_speed(&seen);
    checks.check(steady, format!("a step's time leaves the previews and the first step out: {speeds}"));
    let every_100: Vec<u32> = (1..=more / 100).map(|n| done + n * 100).collect();
    checks.check(
        preview_steps(&seen) == every_100.iter().map(|step| (*step, 3)).collect::<Vec<_>>(),
        format!("three previews every 100 steps: {:?}", preview_steps(&seen)),
    );
    let mut saved: Vec<u32> = seen.checkpoints.iter().map(|(step, _)| *step).collect();
    saved.sort();
    checks.check(saved == every_100, format!("a LoRA file every 100 steps, the last of them the finished one: {saved:?}"));
    let listed = runs::run_checkpoints(&run.run_dir, &name, done, end);
    checks.check(
        listed.iter().map(|c| c.step).collect::<Vec<_>>() == every_100 && listed.last().is_some_and(|c| c.is_final),
        format!("…and on disk: {:?}", listed.iter().map(|c| (c.step, c.is_final)).collect::<Vec<_>>()),
    );
    let losses = runs::read_losses(&run.run_dir, 100_000);
    checks.check(losses.len() as u32 >= more - 2 && losses.iter().all(|(_, loss)| loss.is_finite()), format!("a loss for every step, none of them broken: {}", losses.len()));
    let manifest = runs::RunManifest::load(&run.run_dir);
    checks.check(
        manifest.as_ref().is_some_and(|m| m.status == runs::RunStatus::Finished && m.last_step == end && m.continued_from == source.continued_from),
        format!("run.json says Finished at {end}: {:?}", manifest.as_ref().map(|m| (m.status, m.last_step))),
    );
    // (The run it started from had finished: its LoRA stays, and this one's
    // is beside it under the next free name.)
    let installed = run.installed_to_comfy.clone().unwrap_or_default();
    checks.check(installed.is_file() && before.installed.iter().all(|old| comfy_loras_dir().join(old) != installed), format!("its LoRA is in ComfyUI's LoRAs folder, beside the earlier one: {}", installed.display()));
    println!("== loss: first 20 steps {:.4}, last 20 steps {:.4}", mean(&losses[..losses.len().min(20)]), mean(&losses[losses.len().saturating_sub(20)..]));
    report(&checks);
}

/// The mean of the losses in `steps`.
fn mean(steps: &[(u32, f32)]) -> f32 {
    steps.iter().map(|(_, loss)| loss).sum::<f32>() / steps.len().max(1) as f32
}
