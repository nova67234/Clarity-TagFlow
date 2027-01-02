//! How a picture was made (Advanced settings): the info button in the corner
//! of a Text to Image picture turns the picture into a see-through card with
//! its prompt and settings, as the file records them, and a button that makes
//! it again. The info button turns it back.

use super::*;
use serde_json::Value;

/// The card's gray, see-through.
const GRAY: Color32 = Color32::from_rgba_premultiplied(37, 37, 40, 200);
/// The quieter words on it (it's the same gray in every theme).
const QUIET: Color32 = Color32::from_rgb(208, 208, 212);
const WRONG: Color32 = Color32::from_rgb(255, 150, 140);
/// The viewer rounds its picture's corners by this.
const ROUND: u8 = 22;
/// From the picture's edge to the card's words.
const INSET: f32 = 20.0;
const PILL_H: f32 = 36.0;

/// How a picture was made.
struct Made {
    prompt: String,
    negative: String,
    /// The settings, in the order the card has them.
    facts: Vec<(&'static str, String)>,
    /// The job that made it, if the file has it.
    job: Option<GenJob>,
}

/// The card, open over the picture at `path`.
pub(in crate::generate) struct Card {
    path: PathBuf,
    /// `None`: the file doesn't say.
    made: Option<Made>,
    /// Remake was clicked, and why it couldn't start if it couldn't.
    asked: bool,
    refused: Option<String>,
}

/// The negative the family's workflow adds to the user's own.
fn built_in_negative(family: GenFamily) -> &'static str {
    match family {
        GenFamily::Sdxl => SDXL_NEG,
        GenFamily::Anima => ANIMA_NEG,
        _ => "",
    }
}

/// The job behind `graph`, for one of the app's own workflows. The workflow
/// built from the job has to come out as the very graph it was read from, so
/// a picture that was made in another way (an imported workflow, an older
/// version's settings) is never taken for one of these.
fn own_job(family: GenFamily, graph: &Value) -> Option<GenJob> {
    let nodes = graph.as_object()?;
    let linked = |link: &Value| nodes.get(link.get(0)?.as_str()?);
    let inputs_of = |class: &str| nodes.values().find(|n| n["class_type"] == class).map(|n| &n["inputs"]);
    let file = |class: &str, key: &str| inputs_of(class).and_then(|inputs| inputs[key].as_str());
    let int = |v: &Value| v.as_i64().and_then(|n| i32::try_from(n).ok());

    let sampler = inputs_of("KSampler")?;
    let mut positive = linked(&sampler["positive"])?;
    let mut guidance = sampler["cfg"].as_f64()? as f32;
    if positive["class_type"] == "FluxGuidance" {
        guidance = positive["inputs"]["guidance"].as_f64()? as f32;
        positive = linked(&positive["inputs"]["conditioning"])?;
    }
    let latent = &linked(&sampler["latent_image"])?["inputs"];

    // The user's negative, the family's own after it, then the embeddings.
    let negative = linked(&sampler["negative"])?["inputs"]["text"].as_str().unwrap_or_default();
    let own = built_in_negative(family);
    let (negative, neg_embeds) = match negative.rfind(own).filter(|_| !own.is_empty()) {
        Some(i) => (negative[..i].trim_end_matches(", "), negative[i + own.len()..].trim_start()),
        None => (negative, ""),
    };

    let variant = |is: &dyn Fn(GenModel) -> bool| GenModel::all_for(family).iter().copied().find(|m| is(*m));
    let (model, checkpoint) = match family {
        GenFamily::Flux => (variant(&|m| file("UnetLoaderGGUF", "unet_name") == Some(m.unet_file()))?, None),
        GenFamily::ZImage => (variant(&|m| file("CLIPLoader", "clip_name") == Some(m.zimage_te_file()))?, None),
        _ => {
            let used = file("CheckpointLoaderSimple", "ckpt_name").or_else(|| file("UNETLoader", "unet_name"))?;
            (family.default_model(), (!family.builtin_ckpt_files().contains(&used)).then(|| used.to_string()))
        }
    };

    let mut loras: Vec<(u32, String, f32)> = nodes
        .iter()
        .filter(|(_, n)| n["class_type"] == "LoraLoader")
        .filter_map(|(id, n)| {
            let inputs = &n["inputs"];
            Some((id.parse().ok()?, inputs["lora_name"].as_str()?.to_string(), inputs["strength_model"].as_f64()? as f32))
        })
        .collect();
    loras.sort_by_key(|(id, ..)| *id);
    // (The picture whose depth it followed isn't named: the map it came to
    // is, and making it again uses that.)
    let depth = depth_control::of_graph(nodes);
    let map = depth.as_ref().and_then(|depth| depth.picture.file_name()).map(|name| name.to_string_lossy().into_owned());

    let job = GenJob {
        model,
        prompt: positive["inputs"]["text"].as_str()?.to_string(),
        steps: int(&sampler["steps"])?,
        guidance,
        width: int(&latent["width"])?,
        height: int(&latent["height"])?,
        seed: sampler["seed"].as_i64()?,
        checkpoint,
        loras: loras.into_iter().map(|(_, file, strength)| (file, strength)).collect(),
        // (Already in the prompt's text.)
        pos_embeds: String::new(),
        neg_embeds: neg_embeds.to_string(),
        negative: negative.to_string(),
        frames: 0,
        fps: 0,
        i2v: false,
        src_image: None,
        end_image: None,
        depth,
        imported_workflow: None,
        out_dir: None,
        remote: false,
    };
    // (ComfyUI adds to a node that loads a picture which one that was.)
    let mut asked = graph.clone();
    for node in asked.as_object_mut()?.values_mut().filter_map(Value::as_object_mut) {
        node.remove("is_changed");
    }
    (build_workflow(&job, map.as_deref(), None) == asked).then_some(job)
}

/// The job that runs a picture's own graph again: for one the app didn't
/// build itself.
fn imported_job(family: GenFamily, meta: &crate::sd_metadata::DroppedMeta, graph: String) -> GenJob {
    let int = |v: Option<i64>, or: i32| v.and_then(|n| i32::try_from(n).ok()).unwrap_or(or);
    GenJob {
        model: family.default_model(),
        prompt: meta.positive.clone(),
        steps: int(meta.steps, 0),
        guidance: meta.cfg.unwrap_or_default() as f32,
        width: int(meta.width, 0),
        height: int(meta.height, 0),
        seed: meta.seed.unwrap_or_default(),
        checkpoint: None,
        loras: Vec::new(),
        pos_embeds: String::new(),
        neg_embeds: String::new(),
        negative: meta.negative.clone(),
        frames: 0,
        fps: 0,
        i2v: false,
        src_image: None,
        end_image: None,
        depth: None,
        imported_workflow: Some(graph),
        out_dir: None,
        remote: false,
    }
}

/// What the file at `path`, made in `family`'s view, says about itself.
fn read(path: &Path, family: GenFamily) -> Option<Made> {
    let meta = crate::sd_metadata::read_generation(path)?;
    let graph = meta.workflow_api.as_deref().and_then(crate::sd_metadata::parse_comfy_json);
    let job = graph.as_ref().map(|graph| {
        own_job(family, graph).unwrap_or_else(|| imported_job(family, &meta, meta.workflow_api.clone().unwrap_or_default()))
    });
    // What the graph's nodes have under `key`, for what the settings line
    // leaves out (an imported workflow's hardly says anything).
    let in_graph = |key: &str| -> Option<String> {
        let nodes = graph.as_ref()?.as_object()?;
        nodes.values().find_map(|n| n["inputs"][key].as_str()).map(str::to_string)
    };
    let said = |key: &str| meta.settings.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone());

    let mut facts = Vec::new();
    let mut fact = |name, value: Option<String>| facts.extend(value.filter(|v| !v.is_empty()).map(|v| (name, v)));
    let model = said("Model").or_else(|| {
        in_graph("ckpt_name").or_else(|| in_graph("unet_name")).map(|file| ckpt_display_name(&file).to_string())
    });
    fact("Model", model);
    let loras: Vec<String> = meta
        .loras
        .iter()
        .map(|(file, strength)| format!("{} at {}", ckpt_display_name(file), (strength * 100.0).round() / 100.0))
        .collect();
    fact(if loras.len() == 1 { "LoRA" } else { "LoRAs" }, Some(loras.join("\n")));
    let depth = graph.as_ref().and_then(Value::as_object).and_then(depth_control::of_graph);
    fact("Depth", depth.map(|depth| format!("Followed a picture's, at {}", (depth.strength * 100.0).round() / 100.0)));
    fact("Size", meta.width.zip(meta.height).map(|(w, h)| format!("{w} × {h}")));
    fact("Steps", meta.steps.map(|n| n.to_string()));
    // (Flux samples at 1 and is guided by a node of its own: the job knows.)
    let own = job.as_ref().filter(|job| job.imported_workflow.is_none());
    fact("Guidance", own.map(|job| job.guidance).or(meta.cfg.map(|cfg| cfg as f32)).map(guidance_text));
    let sampler = said("Sampler").or_else(|| in_graph("sampler_name"));
    let schedule = said("Schedule type").or_else(|| in_graph("scheduler"));
    fact("Sampler", sampler.map(|s| schedule.map_or(s.clone(), |schedule| format!("{s}, {schedule}"))));
    fact("Seed", meta.seed.map(|n| n.to_string()));

    // Flux doesn't read its negative.
    let negative = if own.is_some() && family == GenFamily::Flux { String::new() } else { meta.negative };
    Some(Made { prompt: meta.positive, negative, facts, job })
}

/// Whether `job` could run now, or what it's missing.
fn can_remake(state: &GenerateState, job: &GenJob) -> Result<(), String> {
    if let Some(depth) = &job.depth {
        if !depth.picture.is_file() {
            return Err("The depth map it followed isn't on this PC.".into());
        }
        if let (depth_control::Ready::No(why), Some(_)) = (depth_control::ready(state), &state.remote_host) {
            return Err(why);
        }
    }
    if let Some(host) = &state.remote_host {
        if job.imported_workflow.is_some() {
            return Err(format!("It was made with an imported workflow, and {host} can't run those."));
        }
        return remote_has(state, host, job.model, job.checkpoint.as_deref())
            .map_err(|why| if why.ends_with('…') { why } else { why + "." });
    }
    if !crate::link::runs_here() {
        return Err(crate::link::missing(state.family.make()));
    }
    if !is_installed() {
        return Err("Text to Image isn't set up on this PC yet.".into());
    }
    let mut missing = match &job.imported_workflow {
        Some(graph) => imported_missing_models(graph, &comfy_base().join("ComfyUI")),
        None => missing_files(job.model, job.checkpoint.as_deref()),
    };
    if job.depth.as_ref().is_some_and(|depth| depth_control::missing(depth).is_some()) {
        missing.push(depth_control::CONTROL.to_string());
    }
    if !job.loras.is_empty() {
        let here = scan_loras();
        missing.extend(job.loras.iter().map(|(file, _)| file.clone()).filter(|file| !here.contains(file)));
    }
    #[cfg(test)]
    if DOWNLOADED_FOR_TEST.get() == Some(true) {
        missing.clear();
    }
    if missing.is_empty() { Ok(()) } else { Err(format!("This PC doesn't have {} any more.", missing.join(", "))) }
}

/// Make the picture again: its own model, prompt, size and settings, with a
/// new seed (its own would give the very same picture). What the view has
/// set, and what's in its prompt box, stay as they are.
fn remake(state: &mut GenerateState, job: &GenJob, ctx: &egui::Context) -> Result<(), String> {
    can_remake(state, job)?;
    let tile = job.imported_workflow.is_none().then(|| {
        match &job.checkpoint {
            Some(file) => models::Pick::Checkpoint(file.clone()),
            None => models::Pick::Builtin(job.model),
        }
        .key()
    });
    start_job(state, GenJob { seed: random_seed(), ..job.clone() }, tile, ctx);
    if state.running { Ok(()) } else { Err(state.status.clone()) }
}

/// The info button on the picture at `path`, and its card while that's open.
/// `outline` is the whole picture, which runs past `viewport` when it's
/// zoomed in. True while the card covers the picture.
pub(in crate::generate) fn show(
    ui: &mut egui::Ui,
    state: &mut GenerateState,
    outline: egui::Rect,
    viewport: egui::Rect,
    path: &Path,
) -> bool {
    // It's about one picture: the next one is shown as a picture.
    let mut card = state.made_card.take().filter(|card| card.path == path);
    let seen = outline.intersect(viewport);
    let open = card.is_some();
    if let Some(card) = &mut card {
        draw(ui, state, card, outline, viewport);
    }
    let at = seen.right_bottom() - egui::Vec2::splat(crate::similar::BUTTON_IN);
    let tip = if open { "Back to the image" } else { "How this image was made" };
    if crate::similar::round_button(ui, at, "made_button", egui::include_image!("../../../icons/info.svg"), open, tip) {
        card = (!open).then(|| Card {
            path: path.to_path_buf(),
            made: read(path, state.family),
            asked: false,
            refused: None,
        });
    }
    state.made_card = card;
    open
}

/// The card, exactly over the picture.
fn draw(ui: &mut egui::Ui, state: &mut GenerateState, card: &mut Card, outline: egui::Rect, viewport: egui::Rect) {
    let seen = outline.intersect(viewport);
    let edge = egui::Stroke::new(1.0_f32, Color32::from_white_alpha(40));
    ui.painter()
        .with_clip_rect(viewport)
        .rect(outline, CornerRadius::same(ROUND), GRAY, edge, egui::StrokeKind::Inside);
    // The picture under it isn't dragged, zoomed or right-clicked meanwhile.
    ui.interact(seen, ui.id().with("made_card"), egui::Sense::click_and_drag());

    let mut bottom = seen.bottom() - crate::similar::BUTTON_IN - PILL_H / 2.0 - 10.0;
    if card.made.as_ref().is_some_and(|made| made.job.is_some()) {
        remake_pill(ui, state, card, seen);
        if let Some((note, color)) = note(state, card, ui.ctx()) {
            let galley = ui.painter().layout(note, medium(12.5), color, seen.width() - 2.0 * INSET);
            bottom -= galley.size().y;
            ui.painter().galley(egui::pos2(seen.left() + INSET, bottom), galley, color);
            bottom -= 8.0;
        }
    }
    let body = egui::Rect::from_min_max(seen.min + egui::vec2(INSET, INSET - 2.0), egui::pos2(seen.right() - INSET + 6.0, bottom));
    if !body.is_positive() {
        return;
    }
    let mut ui = ui.new_child(
        egui::UiBuilder::new().id_salt("made_words").max_rect(body).layout(Layout::top_down(Align::Min)),
    );
    ui.set_clip_rect(body.intersect(ui.clip_rect()));
    egui::ScrollArea::vertical().id_salt(&card.path).auto_shrink(false).show(&mut ui, |ui| {
        ui.set_max_width(ui.available_width() - 6.0);
        words(ui, card.made.as_ref());
    });
}

/// What the card says.
fn words(ui: &mut egui::Ui, made: Option<&Made>) {
    ui.spacing_mut().item_spacing.y = 4.0;
    ui.label(RichText::new("How this image was made").font(semibold(16.0)).color(Color32::WHITE));
    let Some(made) = made else {
        ui.label(RichText::new("The file doesn't say.").font(medium(13.0)).color(QUIET));
        return;
    };
    for (name, text) in [("Prompt", &made.prompt), ("Negative prompt", &made.negative)] {
        if text.trim().is_empty() {
            continue;
        }
        ui.add_space(10.0);
        copy_heading(ui, name, text);
        ui.add(egui::Label::new(RichText::new(text.trim()).font(medium(13.0)).color(Color32::WHITE)).selectable(true));
    }
    ui.add_space(12.0);
    for (name, value) in &made.facts {
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            let (rect, _) = ui.allocate_exact_size(egui::vec2(66.0, 18.0), egui::Sense::hover());
            ui.painter().text(rect.left_top(), egui::Align2::LEFT_TOP, *name, medium(13.0), QUIET);
            ui.vertical(|ui| {
                ui.add(egui::Label::new(RichText::new(value).font(medium(13.0)).color(Color32::WHITE)).selectable(true));
            });
        });
    }
}

/// `name` over its text, with a button that copies the text; the button is a
/// tick for a moment after.
fn copy_heading(ui: &mut egui::Ui, name: &str, text: &str) {
    let id = ui.id().with(name);
    let now = ui.input(|i| i.time);
    let copied = ui.data(|d| d.get_temp::<f64>(id)).is_some_and(|at| now - at < 1.5);
    ui.horizontal(|ui| {
        ui.label(RichText::new(name).font(semibold(12.5)).color(QUIET));
        let icon = if copied {
            egui::include_image!("../../../icons/check.svg")
        } else {
            egui::include_image!("../../../icons/copy.svg")
        };
        let image = egui::Image::new(icon).fit_to_exact_size(egui::vec2(14.0, 14.0)).tint(QUIET).sense(egui::Sense::click());
        if ui.add(image).on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Copy").clicked() {
            ui.ctx().copy_text(text.trim().to_string());
            ui.data_mut(|d| d.insert_temp(id, now));
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(1600));
        }
    });
}

/// The line over the button: how the remake is going, or why it isn't.
fn note(state: &GenerateState, card: &Card, ctx: &egui::Context) -> Option<(String, Color32)> {
    if let Some(why) = &card.refused {
        Some((why.clone(), WRONG))
    } else if card.asked && state.running {
        Some((warming_status(state, ctx).unwrap_or_else(|| state.status.clone()), QUIET))
    } else if card.asked && state.status_err {
        Some(("That didn't work. The log in Text to Image says why.".into(), WRONG))
    } else {
        None
    }
}

/// "Remake image", in the card's other corner; its icon alone on a picture
/// too narrow for the words.
fn remake_pill(ui: &mut egui::Ui, state: &mut GenerateState, card: &mut Card, seen: egui::Rect) {
    let label = if state.running && card.asked { "Remaking…" } else { "Remake image" };
    let words = ui.painter().layout_no_wrap(label.to_string(), semibold(13.0), Color32::WHITE);
    let edge = crate::similar::BUTTON_IN - PILL_H / 2.0;
    let wide = 14.0 + 18.0 + 8.0 + words.size().x + 16.0;
    let fits = wide + PILL_H + 3.0 * edge <= seen.width();
    let size = egui::vec2(if fits { wide } else { PILL_H }, PILL_H);
    let rect = egui::Rect::from_min_size(seen.left_bottom() + egui::vec2(edge, -edge - PILL_H), size);

    let ready = !state.running;
    let sense = if ready { egui::Sense::click() } else { egui::Sense::hover() };
    let resp = ui.interact(rect, ui.id().with("remake_button"), sense);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, ready, "Remake image"));
    let hot = ready && (resp.hovered() || resp.has_focus());
    let ink = Color32::from_white_alpha(if ready { 255 } else { 130 });
    ui.painter().rect(
        rect,
        PILL_H / 2.0,
        Color32::from_black_alpha(if hot { 200 } else { 140 }),
        egui::Stroke::new(1.0_f32, Color32::from_white_alpha(if hot { 90 } else { 40 })),
        egui::StrokeKind::Inside,
    );
    let icon = egui::pos2(if fits { rect.left() + 14.0 + 9.0 } else { rect.center().x }, rect.center().y);
    egui::Image::new(egui::include_image!("../../../icons/retry.svg"))
        .tint(ink)
        .paint_at(ui, egui::Rect::from_center_size(icon, egui::vec2(18.0, 18.0)));
    if fits {
        let at = egui::pos2(icon.x + 9.0 + 8.0, rect.center().y - words.size().y / 2.0);
        ui.painter().galley_with_override_text_color(at, words, ink);
    }
    if !ready {
        resp.on_hover_text(format!("{} is making an image.", state.family.title()));
        return;
    }
    let tip = "Make it again: same prompt and settings, new seed. What you've typed in Text to Image stays.";
    if resp.on_hover_text(tip).on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
        && let Some(job) = card.made.as_ref().and_then(|made| made.job.clone())
    {
        card.asked = true;
        card.refused = remake(state, &job, ui.ctx()).err();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slider::rig::Rig;

    fn job(model: GenModel) -> GenJob {
        GenJob {
            model,
            prompt: "a red fox, steps: up a hill \nin snow ".into(),
            steps: 9,
            guidance: 3.6,
            width: 832,
            height: 1216,
            seed: 22_544_229_630_328,
            checkpoint: None,
            loras: vec![("detail.safetensors".into(), 0.8), ("film.safetensors".into(), -1.25)],
            pos_embeds: "embedding:good".into(),
            neg_embeds: "(embedding:bad:0.70)".into(),
            negative: "blurry, low quality".into(),
            frames: 0,
            fps: 0,
            i2v: false,
            src_image: None,
            end_image: None,
            depth: None,
            imported_workflow: None,
            out_dir: None,
            remote: false,
        }
    }

    /// A picture as a run saves it: ComfyUI's graph, and the app's own line.
    fn picture(name: &str, job: &GenJob, graph: &Value) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("clarity_made_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        let png = add_png_text(&blank_png(64, 64), "prompt", &graph.to_string());
        let params = build_params(job, ImportedOverrides { prompt: true, negative: true, seed: true });
        std::fs::write(&path, add_png_text(&png, "parameters", &params)).unwrap();
        path
    }

    const OWN: [GenModel; 9] = [
        GenModel::SchnellQ4,
        GenModel::SchnellQ8,
        GenModel::DevQ4,
        GenModel::DevQ8,
        GenModel::ZImageFast,
        GenModel::ZImageQuality,
        GenModel::SdxlBase,
        GenModel::AnimaBase,
        GenModel::Krea2Turbo,
    ];

    /// A picture that followed another's depth gives back the map it was made
    /// with, wherever that was; the sampler's model is the one that follows
    /// it, after the LoRAs.
    #[test]
    fn a_picture_gives_back_the_depth_it_followed() {
        let map = "clarity_depth_00112233aabbccdd.png";
        let depth = depth_control::Depth { picture: depth_control::sent_map(map), strength: 0.8, is_map: true };
        let krea = GenJob { depth: Some(depth.clone()), guidance: 1.0, ..job(GenModel::Krea2Turbo) };
        let graph = build_workflow(&krea, Some(map), None);
        let from = |node: &str, input: &str| graph[node]["inputs"][input].clone();
        assert_eq!(from("8", "model"), serde_json::json!(["21", 0]));
        assert_eq!(from("21", "model"), serde_json::json!(["101", 0]));
        assert_eq!((from("21", "image"), from("20", "image")), (serde_json::json!(["20", 0]), map.into()));
        assert_eq!(from("21", "control_name"), depth_control::CONTROL);

        // (As ComfyUI writes it in the file.)
        let mut kept = graph.clone();
        kept["20"]["is_changed"] = serde_json::json!(["13411eb8ece3be13"]);
        let made = read(&picture("followed.png", &krea, &kept), GenFamily::Krea2).unwrap();
        assert!(made.facts.contains(&("Depth", "Followed a picture's, at 0.8".to_string())), "{:?}", made.facts);
        let again = made.job.unwrap();
        assert_eq!((again.depth.as_ref(), &again.imported_workflow), (Some(&depth), &None));
        assert_eq!(build_workflow(&again, Some(map), None), graph);

        // Without its map it can't be made again, and says so.
        let state = GenerateState::new(GenFamily::Krea2);
        assert_eq!(can_remake(&state, &again), Err("The depth map it followed isn't on this PC.".into()));

        // One that followed nothing has none of it.
        let plain = job(GenModel::Krea2Turbo);
        let graph = build_workflow(&plain, None, None);
        assert!(graph.get("20").is_none() && graph["8"]["inputs"]["model"] == serde_json::json!(["101", 0]));
        // A name that would leave ComfyUI's folder isn't followed.
        let out = build_workflow(&krea, Some("../../secret.png"), None);
        assert!(depth_control::of_graph(out.as_object().unwrap()).is_none());
    }

    /// The job read back from each of the app's workflows builds the same
    /// one again, and names the model variant it was for.
    #[test]
    fn a_picture_gives_back_its_job() {
        for model in OWN {
            let mut asked = vec![job(model)];
            asked.push(GenJob { negative: String::new(), neg_embeds: String::new(), loras: vec![], ..job(model) });
            asked.push(GenJob { negative: String::new(), ..job(model) });
            if model.family().uses_checkpoint_picker() {
                asked.push(GenJob { checkpoint: Some("mine_v2.safetensors".into()), ..job(model) });
            }
            for asked in asked {
                let graph = build_workflow(&asked, None, None);
                // (Through text, as a file has it.)
                let graph: Value = serde_json::from_str(&graph.to_string()).unwrap();
                let read = own_job(model.family(), &graph).unwrap_or_else(|| panic!("{model:?}: {graph}"));
                assert_eq!((read.model, &read.checkpoint, read.seed), (model, &asked.checkpoint, asked.seed));
                assert_eq!((read.steps, read.guidance, &read.loras), (9, 3.6, &asked.loras));
                assert_eq!(read.prompt, "a red fox, steps: up a hill \nin snow  embedding:good");
                if !built_in_negative(model.family()).is_empty() {
                    assert_eq!((&read.negative, &read.neg_embeds), (&asked.negative, &asked.neg_embeds));
                }
            }
            // Made some other way: not one of the app's.
            let mut graph = build_workflow(&job(model), None, None);
            for node in graph.as_object_mut().unwrap().values_mut().filter(|n| n["class_type"] == "KSampler") {
                node["inputs"]["denoise"] = serde_json::json!(0.5);
            }
            assert!(own_job(model.family(), &graph).is_none(), "{model:?}");
        }
    }

    #[test]
    fn the_card_says_what_the_file_does() {
        let krea = GenJob { checkpoint: Some("moody_v9.safetensors".into()), guidance: 1.0, ..job(GenModel::Krea2Turbo) };
        let path = picture("krea.png", &krea, &build_workflow(&krea, None, None));
        let made = read(&path, GenFamily::Krea2).unwrap();
        assert_eq!(made.prompt, "a red fox, steps: up a hill \nin snow  embedding:good");
        assert_eq!(made.negative, "", "Krea 2 has none");
        let facts: Vec<_> = made.facts.iter().map(|(k, v)| (*k, v.as_str())).collect();
        assert_eq!(
            facts,
            [
                ("Model", "moody_v9"),
                ("LoRAs", "detail at 0.8\nfilm at -1.25"),
                ("Size", "832 × 1216"),
                ("Steps", "9"),
                ("Guidance", "1.0"),
                ("Sampler", "Euler, Simple"),
                ("Seed", "22544229630328"),
            ]
        );
        // Flux's guidance is a node's of its own, and its negative isn't read.
        let flux = job(GenModel::DevQ8);
        let made = read(&picture("flux.png", &flux, &build_workflow(&flux, None, None)), GenFamily::Flux).unwrap();
        assert!(made.facts.contains(&("Guidance", "3.6".into())) && made.negative.is_empty());
        assert!(made.facts.contains(&("Model", "FLUX.1-dev".into())));

        // An imported workflow: what its graph says, and that very graph to run.
        let mut graph = build_workflow(&job(GenModel::SdxlBase), None, None);
        graph["6"]["inputs"]["denoise"] = serde_json::json!(0.5);
        let imported = GenJob { imported_workflow: Some(graph.to_string()), ..job(GenModel::SdxlBase) };
        let made = read(&picture("imported.png", &imported, &graph), GenFamily::Sdxl).unwrap();
        assert!(made.facts.contains(&("Model", "sd_xl_base_1.0".into())), "{:?}", made.facts);
        assert!(made.facts.contains(&("Sampler", "dpmpp_2m, karras".into())));
        let again = made.job.unwrap();
        let (ran, _) = override_imported(again.imported_workflow.as_ref().unwrap(), &again).unwrap();
        let text = |v: &Value, id: &str| v[id]["inputs"]["text"].as_str().unwrap().trim().to_string();
        assert_eq!((text(&ran, "3"), text(&ran, "4")), (text(&graph, "3"), text(&graph, "4")));

        let plain = path.with_file_name("plain.png");
        std::fs::write(&plain, blank_png(64, 64)).unwrap();
        assert!(read(&plain, GenFamily::Krea2).is_none());
    }

    struct Viewer {
        fonts: bool,
        state: GenerateState,
        path: PathBuf,
        outline: egui::Rect,
        covered: bool,
        under: u32,
    }

    const VIEWPORT: egui::Rect = egui::Rect::from_min_max(egui::pos2(20.0, 10.0), egui::pos2(620.0, 610.0));

    fn scene(ui: &mut egui::Ui, v: &mut Viewer) {
        if !v.fonts {
            let mut fonts = egui::FontDefinitions::default();
            crate::tag_manager::add_fonts(&mut fonts);
            ui.ctx().set_fonts(fonts);
            v.fonts = true;
            return;
        }
        v.under += u32::from(ui.interact(VIEWPORT, ui.id().with("picture"), egui::Sense::click()).clicked());
        v.covered = super::super::super::show_made(ui, &mut v.state, v.outline, VIEWPORT, &v.path);
    }

    fn viewer(path: PathBuf) -> Rig<Viewer> {
        INSTALLED_FOR_TEST.set(Some(true));
        DOWNLOADED_FOR_TEST.set(Some(true));
        JOBS_FOR_TEST.set(Some(Vec::new()));
        let mut state = GenerateState::new(GenFamily::Krea2);
        state.gen_images.clear();
        state.set_prompt("what the user typed".into());
        let outline = egui::Rect::from_center_size(VIEWPORT.center(), egui::vec2(410.0, 600.0));
        let mut rig = Rig::new(Viewer { fonts: false, state, path, outline, covered: false, under: 0 }, scene);
        rig.screen = egui::vec2(640.0, 620.0);
        rig.idle();
        rig
    }

    /// The gray over the picture: its rectangle, and what it's cut to.
    fn gray(rig: &Rig<Viewer>) -> Option<(egui::Rect, CornerRadius, egui::Rect)> {
        rig.shapes.iter().find_map(|s| match &s.shape {
            egui::Shape::Rect(r) if r.fill == GRAY => Some((r.rect, r.corner_radius, s.clip_rect)),
            _ => None,
        })
    }

    fn info_at(rig: &Rig<Viewer>) -> egui::Pos2 {
        rig.state.outline.intersect(VIEWPORT).right_bottom() - egui::vec2(28.0, 28.0)
    }

    /// The info button turns the picture into the card and back, and another
    /// picture is shown as a picture.
    #[test]
    fn the_info_button_covers_the_picture_and_gives_it_back() {
        let krea = job(GenModel::Krea2Turbo);
        let path = picture("card.png", &krea, &build_workflow(&krea, None, None));
        let mut rig = viewer(path);
        assert!(gray(&rig).is_none() && !rig.state.covered);
        rig.click(info_at(&rig));
        rig.idle();
        assert!(rig.state.covered);
        let outline = rig.state.outline;
        assert_eq!(gray(&rig), Some((outline, CornerRadius::same(22), VIEWPORT)), "the picture's own outline");
        for text in ["How this image was made", "Prompt", "Model", "Krea 2 Turbo", "832 × 1216", "Remake image"] {
            assert_eq!(rig.texts(text).len(), 1, "{text}");
            assert!(outline.contains_rect(rig.texts(text)[0]), "{text}");
        }
        assert!(rig.texts("Negative prompt").is_empty());
        let remake = rig.texts("Remake image")[0];
        assert!(remake.center().x < outline.center().x, "on the left");
        assert!((remake.center().y - info_at(&rig).y).abs() < 3.0, "level with the info button");
        // The picture under it gets none of the clicks.
        let under = rig.state.under;
        rig.click(outline.center() + egui::vec2(0.0, 150.0));
        rig.idle();
        assert_eq!(rig.state.under, under);

        // Zoomed in, it's still the picture's outline, with the buttons in view.
        rig.state.outline = egui::Rect::from_center_size(VIEWPORT.center(), egui::vec2(1600.0, 2400.0));
        rig.idle();
        assert_eq!(gray(&rig).unwrap().0, rig.state.outline);
        assert!(VIEWPORT.contains_rect(rig.texts("Remake image")[0]));
        rig.click(info_at(&rig));
        rig.idle();
        assert!(gray(&rig).is_none() && !rig.state.covered, "the picture is back");

        rig.click(info_at(&rig));
        rig.idle();
        assert!(rig.state.covered);
        rig.state.path = rig.state.path.with_file_name("another.png");
        rig.idle();
        assert!(gray(&rig).is_none() && !rig.state.covered);
        // A file that says nothing: so does the card, with nothing to remake.
        rig.click(info_at(&rig));
        rig.idle();
        assert_eq!(rig.texts("The file doesn't say.").len(), 1);
        assert!(rig.texts("Remake image").is_empty());
    }

    /// A narrow picture has the button's icon alone, clear of the other one.
    #[test]
    fn a_narrow_picture_still_has_both_buttons() {
        let krea = job(GenModel::Krea2Turbo);
        let mut rig = viewer(picture("narrow.png", &krea, &build_workflow(&krea, None, None)));
        rig.state.outline = egui::Rect::from_center_size(VIEWPORT.center(), egui::vec2(150.0, 600.0));
        rig.idle();
        rig.click(info_at(&rig));
        rig.idle();
        assert!(rig.texts("Remake image").is_empty());
        rig.click(rig.state.outline.left_bottom() + egui::vec2(28.0, -28.0));
        assert_eq!(JOBS_FOR_TEST.with_borrow(|jobs| jobs.as_ref().unwrap().len()), 1);
    }

    /// Remake runs the picture's own job with another seed, and leaves the
    /// view as the user has it.
    #[test]
    fn remake_makes_it_again() {
        let krea = GenJob { checkpoint: Some("moody_v9.safetensors".into()), ..job(GenModel::Krea2Turbo) };
        let mut rig = viewer(picture("remake.png", &krea, &build_workflow(&krea, None, None)));
        rig.click(info_at(&rig));
        rig.idle();
        let remake = |rig: &Rig<Viewer>| rig.texts("Remake image")[0].center();

        // Its model is gone: it says so, and nothing runs.
        DOWNLOADED_FOR_TEST.set(None);
        rig.click(remake(&rig));
        rig.idle();
        let gone = rig.state.state.made_card.as_ref().unwrap().refused.clone().unwrap();
        assert!(gone.starts_with("This PC doesn't have moody_v9.safetensors, "), "{gone}");
        assert!(gone.contains("detail.safetensors, film.safetensors"), "{gone}");
        assert_eq!(rig.texts(&gone).len(), 1);
        assert!(rig.texts(&gone)[0].bottom() < remake(&rig).y - 18.0, "over the button");
        assert!(!rig.state.state.running);

        DOWNLOADED_FOR_TEST.set(Some(true));
        rig.click(remake(&rig));
        rig.idle();
        assert!(rig.state.state.running && rig.texts(&gone).is_empty());
        assert_eq!(rig.texts("Remaking…").len(), 1);
        rig.click(rig.texts("Remaking…")[0].center());
        rig.idle();
        let jobs = JOBS_FOR_TEST.take().unwrap();
        assert_eq!(jobs.len(), 1, "one at a time");
        assert_ne!(jobs[0].seed, krea.seed);
        let same = GenJob { seed: krea.seed, ..jobs[0].clone() };
        assert_eq!(build_workflow(&same, None, None), build_workflow(&krea, None, None));
        assert_eq!(rig.state.state.run_thumb_key.as_deref(), Some("ckpt-moody_v9"));
        let state = &rig.state.state;
        assert_eq!((state.current_prompt(), &state.checkpoint, state.steps), ("what the user typed", &None, 8));

        // It went wrong: the card says where to look.
        rig.state.state.running = false;
        rig.state.state.status_err = true;
        rig.idle();
        assert_eq!(rig.texts("That didn't work. The log in Text to Image says why.").len(), 1);
        assert_eq!(rig.texts("Remake image").len(), 1);
    }

    /// Pictures made on this PC (MADE_DIR: Krea 2's outputs folder): each gives
    /// back the job that made it.
    #[test]
    #[ignore]
    fn real_pictures() {
        let dir = std::env::var("MADE_DIR").unwrap();
        let (mut own, mut all) = (0, 0);
        for path in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
            if path.extension().is_some_and(|e| e == "png") {
                let made = read(&path, GenFamily::Krea2);
                all += 1;
                own += usize::from(made.is_some_and(|m| {
                    m.facts.len() >= 6 && !m.prompt.is_empty() && m.job.is_some_and(|j| j.imported_workflow.is_none())
                }));
            }
        }
        println!("{own} of {all} pictures give back their job");
        assert_eq!(own, all);
    }

    /// A picture really made again, on this PC's ComfyUI. (Needs Krea 2 set up;
    /// what it makes is taken out of the outputs folder again.)
    #[test]
    #[ignore]
    fn a_picture_is_really_remade() {
        let ctx = egui::Context::default();
        let mut krea = GenJob { width: 768, height: 512, steps: 8, guidance: 1.0, ..job(GenModel::Krea2Turbo) };
        krea.prompt = "A red fox stands on a snowy hill at sunrise, in a sharp wildlife photograph.".into();
        krea.loras.clear();
        krea.pos_embeds.clear();
        let made = read(&picture("real.png", &krea, &build_workflow(&krea, None, None)), GenFamily::Krea2).unwrap();
        let mut state = GenerateState::new(GenFamily::Krea2);
        remake(&mut state, made.job.as_ref().unwrap(), &ctx).unwrap();
        let started = std::time::Instant::now();
        while state.busy() && started.elapsed().as_secs() < 240 {
            super::super::drain_runner(&mut state, &ctx);
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let output = state.last_image.clone();
        stop_server_if_ours();
        let output = output.unwrap_or_else(|| panic!("no picture: {}\n{}", state.status, state.log.join("\n")));
        let kept = std::env::temp_dir().join("ctf_remade.png");
        std::fs::copy(&output, &kept).unwrap();
        std::fs::remove_file(&output).unwrap();
        let again = read(&kept, GenFamily::Krea2).unwrap().job.unwrap();
        assert_ne!(again.seed, krea.seed);
        let same = GenJob { seed: krea.seed, ..again };
        assert_eq!(build_workflow(&same, None, None), build_workflow(&krea, None, None));
        println!("remade in {} s: {}", started.elapsed().as_secs(), kept.display());
    }
}
